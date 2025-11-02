# bomberman_rl
Setup for a project/competition amongst students to train a winning Reinforcement Learning agent for the classic game Bomberman.

## PPO Training (PyTorch, integrated)

A reference PPO agent is implemented under `agent_code/ppo_agent` and integrates with the framework's callbacks (`callbacks.py`) and training hooks (`train.py`). No Gym wrapper is required.

- **Training run (no GUI)**

```bash
python -m bomberman_rl.main play --agents ppo_agent rule_based_agent rule_based_agent rule_based_agent --train 1 --no-gui --n-rounds 200
```

- **Training run (with GUI)**

```bash
python -m bomberman_rl.main play --agents ppo_agent rule_based_agent rule_based_agent rule_based_agent --train 1 --n-rounds 10
```

- **Notes**
- The agent saves weights to `agent_code/ppo_agent/ppo_model.pt` at the end of each round.
- Rewards are shaped from in-game events (see `agent_code/ppo_agent/train.py`).
- Modify network, hyperparameters, or rewards inside `ppo_agent` to experiment.

