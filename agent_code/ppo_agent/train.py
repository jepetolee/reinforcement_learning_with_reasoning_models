from typing import List

import torch
import torch.nn as nn
import torch.optim as optim

import events as e
from .callbacks import state_to_features, ACTIONS, SHARED


def setup_training(self):
    # Share hyperparameters and optimizer across agent instances
    SHARED.gamma = 0.99
    SHARED.gae_lambda = 0.95
    SHARED.clip_range = 0.2
    SHARED.ent_coef = 0.01
    SHARED.vf_coef = 0.5
    SHARED.max_grad_norm = 0.5
    SHARED.update_epochs = 4
    SHARED.batch_size = 256
    SHARED.learning_rate = 3e-4

    if SHARED.optimizer is None:
        SHARED.optimizer = optim.Adam(SHARED.policy.parameters(), lr=SHARED.learning_rate)


def _reward_from_events(self, events: List[str]) -> float:
    # Shaping aligned with settings; tweak to preference
    game_rewards = {
        e.COIN_COLLECTED: 1.0,
        e.COIN_FOUND: 0.1,
        e.CRATE_DESTROYED: 0.2,
        e.KILLED_OPPONENT: 5.0,
        e.KILLED_SELF: -5.0,
        e.GOT_KILLED: -5.0,
        e.INVALID_ACTION: -0.1,
        e.SURVIVED_ROUND: 2.0,
    }
    reward = 0.0
    for ev in events:
        reward += game_rewards.get(ev, 0.0)
    return float(reward)


def game_events_occurred(self, old_game_state: dict, self_action: str, new_game_state: dict, events: List[str]):
    # We rely on values cached in callbacks.act()
    if self._last_state_tensor is None or self._last_action_idx is None:
        return

    reward = _reward_from_events(self, events)
    done = False  # terminal handled in end_of_round

    # Store step into shared buffers
    SHARED.buf_states.append(self._last_state_tensor.squeeze(0))  # [C,H,W]
    SHARED.buf_actions.append(self._last_action_idx)
    SHARED.buf_logps.append(self._last_log_prob)
    SHARED.buf_values.append(self._last_value)
    SHARED.buf_rewards.append(reward)
    SHARED.buf_dones.append(done)


def end_of_round(self, last_game_state: dict, last_action: str, events: List[str]):
    # Final reward for last step
    final_reward = _reward_from_events(self, events)
    if self._last_state_tensor is not None and self._last_action_idx is not None:
        SHARED.buf_states.append(self._last_state_tensor.squeeze(0))
        SHARED.buf_actions.append(self._last_action_idx)
        SHARED.buf_logps.append(self._last_log_prob)
        SHARED.buf_values.append(self._last_value)
        SHARED.buf_rewards.append(final_reward)
        SHARED.buf_dones.append(True)

    # Coordinate update: run once when all our shared instances have finished this round
    round_id = last_game_state['round'] if last_game_state is not None else None
    if round_id is not None:
        count = SHARED.round_done_counts.get(round_id, 0) + 1
        SHARED.round_done_counts[round_id] = count
        if count >= len(SHARED.instance_ids):
            if len(SHARED.buf_states) > 1:
                _ppo_update()
                try:
                    torch.save(SHARED.policy.state_dict(), SHARED.model_path)
                except Exception as ex:
                    self.logger.warning(f"Failed to save PPO model: {ex}")
            # Clear for next round
            SHARED.reset_buffers()
            # Cleanup count to avoid growth
            try:
                del SHARED.round_done_counts[round_id]
            except KeyError:
                pass


def _compute_gae(rewards, values, dones, *, gamma: float, gae_lambda: float):
    T = len(rewards)
    adv = [0.0] * T
    gae = 0.0
    for t in reversed(range(T)):
        next_value = 0.0 if (t == T - 1) else values[t + 1]
        next_non_terminal = 1.0 - float(dones[t])
        delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
        gae = delta + gamma * gae_lambda * next_non_terminal * gae
        adv[t] = gae
    returns = [adv[t] + values[t] for t in range(T)]
    return torch.tensor(adv, dtype=torch.float32), torch.tensor(returns, dtype=torch.float32)


def _ppo_update():
    SHARED.policy.train()

    device = SHARED.device

    states = torch.stack(SHARED.buf_states).to(device)           # [T, C, H, W]
    actions = torch.tensor(SHARED.buf_actions, dtype=torch.long, device=device)  # [T]
    old_logps = torch.tensor(SHARED.buf_logps, dtype=torch.float32, device=device)  # [T]
    values = torch.tensor(SHARED.buf_values, dtype=torch.float32, device=device)    # [T]
    rewards = torch.tensor(SHARED.buf_rewards, dtype=torch.float32, device=device)  # [T]
    dones = torch.tensor(SHARED.buf_dones, dtype=torch.bool, device=device)         # [T]

    adv, returns = _compute_gae(
        rewards.tolist(), values.tolist(), dones.tolist(),
        gamma=SHARED.gamma, gae_lambda=SHARED.gae_lambda
    )
    adv = adv.to(device)
    returns = returns.to(device)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    T = states.size(0)
    idxs = torch.arange(T)

    for _ in range(SHARED.update_epochs):
        perm = torch.randperm(T)
        for start in range(0, T, SHARED.batch_size):
            mb_idx = perm[start:start + SHARED.batch_size]
            mb_states = states[mb_idx]
            mb_actions = actions[mb_idx]
            mb_old_logps = old_logps[mb_idx]
            mb_adv = adv[mb_idx]
            mb_returns = returns[mb_idx]

            logits, values_pred = SHARED.policy(mb_states)
            dist = torch.distributions.Categorical(logits=logits)
            new_logps = dist.log_prob(mb_actions)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_logps - mb_old_logps)
            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1.0 - SHARED.clip_range, 1.0 + SHARED.clip_range) * mb_adv
            policy_loss = -torch.min(surr1, surr2).mean()

            value_loss = nn.functional.mse_loss(values_pred, mb_returns)

            loss = policy_loss + SHARED.vf_coef * value_loss - SHARED.ent_coef * entropy

            SHARED.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(SHARED.policy.parameters(), SHARED.max_grad_norm)
            SHARED.optimizer.step()


