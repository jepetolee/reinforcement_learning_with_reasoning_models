import os
import pickle
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import settings as s


ACTIONS = ['UP', 'RIGHT', 'DOWN', 'LEFT', 'WAIT', 'BOMB']


def _to_device() -> torch.device:
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


from .models.vit import PolicyValueViT


class _Shared:
    def __init__(self):
        self.device = _to_device()
        self.model_path = "ppo_model.pt"
        self.policy: Optional[nn.Module] = None
        self.optimizer: Optional[torch.optim.Optimizer] = None

        # Registered agent instances (for multi-agent shared control)
        self._next_instance_id = 0
        self.instance_ids = {}

        # Per-round coordination: count how many of our agents reported end_of_round
        self.round_done_counts = {}

        # Experience buffers shared across our controlled agents
        self.reset_buffers()

        # Hyperparameters (filled in setup_training)
        self.gamma = 0.99
        self.gae_lambda = 0.95
        self.clip_range = 0.2
        self.ent_coef = 0.01
        self.vf_coef = 0.5
        self.max_grad_norm = 0.5
        self.update_epochs = 4
        self.batch_size = 64
        self.learning_rate = 1e-4

    def ensure_policy(self, train: bool, logger) -> None:
        if self.policy is None:
            mixer = os.environ.get("BOMBER_VIT_MIXER", "gdn")
            embed_dim = int(os.environ.get("BOMBER_VIT_DIM", 64))
            depth = int(os.environ.get("BOMBER_VIT_DEPTH", 2))
            num_heads = int(os.environ.get("BOMBER_VIT_HEADS", 4))
            self.policy = PolicyValueViT(
                in_channels=8,
                num_actions=len(ACTIONS),
                img_size=(s.COLS, s.ROWS),
                embed_dim=embed_dim,
                depth=depth,
                num_heads=num_heads,
                mlp_ratio=4.0,
                drop=0.0,
                attn_drop=0.0,
                patch_size=1,
                use_cls_token=False,
                mixer=mixer,
            ).to(self.device)
            if (not train) and os.path.isfile(self.model_path):
                logger.info("Loading PPO model from saved state.")
                state = torch.load(self.model_path, map_location=self.device)
                self.policy.load_state_dict(state)
            elif not train:
                logger.info("No saved model found; using randomly initialized weights.")

    def register_instance(self, self_obj) -> int:
        if id(self_obj) in self.instance_ids:
            return self.instance_ids[id(self_obj)]
        inst_id = self._next_instance_id
        self._next_instance_id += 1
        self.instance_ids[id(self_obj)] = inst_id
        return inst_id

    def reset_buffers(self):
        self.buf_states = []
        self.buf_actions = []
        self.buf_logps = []
        self.buf_values = []
        self.buf_rewards = []
        self.buf_dones = []


# Global shared singleton
SHARED = _Shared()


def setup(self):
    # Shared model/optimizer state across multiple instances of this agent code
    self.device = SHARED.device
    SHARED.ensure_policy(self.train, self.logger)
    self.policy = SHARED.policy  # convenience alias

    # Assign a stable instance id for multi-agent coordination
    self.instance_id = SHARED.register_instance(self)

    # Runtime scratch vars used between act() and game_events_occurred()
    self._last_state_tensor: Optional[torch.Tensor] = None
    self._last_action_idx: Optional[int] = None
    self._last_log_prob: Optional[float] = None
    self._last_value: Optional[float] = None


def act(self, game_state: dict) -> str:
    self.policy.eval()
    obs = state_to_features(game_state)
    x = torch.from_numpy(obs).unsqueeze(0).to(self.device)  # [1, C, H, W]
    with torch.no_grad():
        logits, value = self.policy(x)
        cat = torch.distributions.Categorical(logits=logits)
        action_idx = int(cat.sample().item()) if self.train else int(torch.argmax(logits, dim=-1).item())
        log_prob = float(cat.log_prob(torch.tensor(action_idx, device=self.device)).item())

        # Debug trace: step, pos, chosen action, top-2 probs, value
        try:
            step = game_state.get('step')
            _, _, _, pos = game_state.get('self')
            probs_soft = torch.softmax(logits, dim=-1).squeeze(0)
            top_probs, top_inds = torch.topk(probs_soft, k=min(2, probs_soft.numel()))
            top_info = ", ".join([f"{ACTIONS[int(i)]}:{float(p):.2f}" for p, i in zip(top_probs.tolist(), top_inds.tolist())])
            self.logger.debug(f"[step {step}] pos={pos} action={ACTIONS[action_idx]} val={float(value.squeeze(0)):.2f} top=[{top_info}]")
        except Exception:
            pass

    # Stash for training callback
    self._last_state_tensor = x.detach().cpu()
    self._last_action_idx = action_idx
    self._last_log_prob = log_prob
    self._last_value = float(value.squeeze(0).item())

    return ACTIONS[action_idx]


def state_to_features(game_state: dict) -> np.ndarray:
    if game_state is None:
        return np.zeros((8, s.COLS, s.ROWS), dtype=np.float32)

    field = game_state['field']
    coins = game_state['coins']
    bombs = game_state['bombs']
    explosion_map = game_state.get('explosion_map')
    self_info = game_state['self']
    others = game_state['others']

    grid = np.zeros((8, s.COLS, s.ROWS), dtype=np.float32)

    grid[0] = (field == -1).astype(np.float32)  # walls
    grid[1] = (field == 1).astype(np.float32)   # crates
    grid[2] = (field == 0).astype(np.float32)   # free

    for x, y in coins:
        grid[3, x, y] = 1.0

    for (x, y), timer in bombs:
        grid[4, x, y] = max(grid[4, x, y], float(timer) / max(1.0, float(s.BOMB_TIMER)))

    if explosion_map is not None:
        norm = max(1.0, float(s.BOMB_TIMER + s.EXPLOSION_TIMER))
        grid[5] = np.clip(explosion_map.astype(np.float32) / norm, 0.0, 1.0)

    _, _, _, (sx, sy) = self_info
    grid[6, sx, sy] = 1.0

    for _, _, _, (ox, oy) in others:
        grid[7, ox, oy] = 1.0

    return grid.astype(np.float32)


