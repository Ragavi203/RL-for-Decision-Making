# RL for Decision Making

Practical PPO baseline with reward shaping and an adversarial multi-agent extension. Designed for quick demos: install, train, visualize.

## Quickstart
1) Create env and install deps (CPU PyTorch by default):
```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2) Train single-agent with reward shaping:
```
python scripts/train_single.py --config configs/single.yaml
```
Logs: `runs/single/` (TensorBoard). Model checkpoints: `checkpoints/single/latest.pt`.

3) Train adversarial multi-agent (zero-sum):
```
python scripts/train_multi.py --config configs/multi.yaml
```
Logs: `runs/multi/`. Checkpoints per agent in `checkpoints/multi/`.

4) Evaluate a trained single-agent policy:
```
python scripts/eval_single.py --config configs/single.yaml --checkpoint checkpoints/single/latest.pt
```

5) Visualize logs:
```
tensorboard --logdir runs
```

## Project layout
- `configs/` – YAML configs for single and multi-agent runs.
- `rl_dm/` – library code.
  - `envs/` – custom MDPs (single-agent sequential optimization and adversarial two-player).
  - `ppo/` – networks, buffer, and PPO update logic.
  - `utils/` – logging, seeding, misc helpers.
- `scripts/` – entrypoints for training/eval demos.
- `runs/`, `checkpoints/` – created at runtime.

## Notes
- Defaults are small to run on CPU quickly. Increase horizons/epochs/hidden sizes for stronger results.
- Reward shaping is configurable via potential-based shaping in configs.
- Multi-agent training alternates updates for protagonist vs adversary in a zero-sum setting.

## Next steps
- Adjust config hyperparameters for your task.
- Extend envs with domain-specific dynamics.
- Add W&B logging by wrapping `rl_dm.utils.logger.TensorboardLogger` if desired.
