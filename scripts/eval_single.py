from __future__ import annotations

import argparse
import sys
from typing import Dict

import torch
import yaml

# Ensure local package is importable when running as a script.
from pathlib import Path as _Path
sys.path.append(str(_Path(__file__).resolve().parents[1]))

from rl_dm.envs.single_env import SequentialEnvConfig, SequentialOptimizationEnv
from rl_dm.ppo.ppo_agent import PPOAgent, PPOConfig
from rl_dm.utils import resolve_device, set_seed


def load_config(path: str) -> Dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def make_env(cfg: Dict) -> SequentialOptimizationEnv:
    env_cfg = SequentialEnvConfig(
        dims=cfg["env"]["dims"],
        max_steps=cfg["env"]["max_steps"],
        target_scale=cfg["env"]["target_scale"],
        action_noise=cfg["env"]["action_noise"],
        dense_reward=cfg["env"]["dense_reward"],
        potential_weight=cfg["env"]["potential_weight"],
        seed=cfg["env"]["seed"],
    )
    return SequentialOptimizationEnv(env_cfg)


def evaluate(env: SequentialOptimizationEnv, agent: PPOAgent, episodes: int, device: torch.device) -> float:
    returns = []
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        ep_rew = 0.0
        while not (done or truncated):
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                mean_action, _ = agent.policy.forward(obs_t)
            action = torch.max(torch.min(mean_action, agent.action_high), agent.action_low)
            obs, reward, done, truncated, _ = env.step(action.cpu().numpy())
            ep_rew += reward
        returns.append(ep_rew)
    return float(sum(returns) / max(1, len(returns)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/single.yaml", help="Path to YAML config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path (.pt).")
    parser.add_argument("--episodes", type=int, default=5, help="Evaluation episodes.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg.get("device", "auto"))
    set_seed(cfg["env"].get("seed"))

    env = make_env(cfg)
    ppo_keys = [
        "update_epochs",
        "minibatch_size",
        "gamma",
        "gae_lambda",
        "clip_coef",
        "ent_coef",
        "vf_coef",
        "max_grad_norm",
        "learning_rate",
        "target_kl",
        "normalize_adv",
        "value_clip",
        "reward_scale",
    ]
    ppo_cfg = PPOConfig(**{k: cfg["ppo"][k] for k in ppo_keys})
    agent = PPOAgent(env.observation_space, env.action_space, ppo_cfg, device, buffer_size=1)

    state = torch.load(args.checkpoint, map_location=device)
    if "model_state" not in state:
        print("Checkpoint missing 'model_state' key", file=sys.stderr)
        sys.exit(1)
    agent.policy.load_state_dict(state["model_state"])

    avg_return = evaluate(env, agent, args.episodes, device)
    print(f"Average return over {args.episodes} episodes: {avg_return:.3f}")


if __name__ == "__main__":
    main()
