from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import gymnasium as gym
import torch
import yaml

# Ensure local package is importable when running as a script.
import sys
from pathlib import Path as _Path
sys.path.append(str(_Path(__file__).resolve().parents[1]))

from rl_dm.envs.single_env import SequentialEnvConfig, SequentialOptimizationEnv
from rl_dm.ppo.ppo_agent import PPOAgent, PPOConfig
from rl_dm.utils import TensorboardLogger, resolve_device, set_seed


def load_config(path: str) -> Dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def make_env(cfg: Dict) -> gym.Env:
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


def evaluate_policy(env: gym.Env, agent: PPOAgent, episodes: int, device: torch.device) -> Dict[str, float]:
    totals = []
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
        totals.append(ep_rew)
    return {"eval_return": float(sum(totals) / max(1, len(totals)))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/single.yaml", help="Path to YAML config.")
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
    rollout_steps = cfg["ppo"]["rollout_steps"]
    agent = PPOAgent(env.observation_space, env.action_space, ppo_cfg, device, buffer_size=rollout_steps)

    logger = TensorboardLogger(cfg["logging"]["log_dir"], cfg["logging"]["run_name"])
    logger.log_config(cfg)

    checkpoint_dir = Path(cfg["logging"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    total_steps = cfg["ppo"]["total_timesteps"]
    global_step = 0
    obs, _ = env.reset()

    while global_step < total_steps:
        for _ in range(rollout_steps):
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
            action_data = agent.select_action(obs_t)
            next_obs, reward, terminated, truncated, info = env.step(action_data["action"].cpu().numpy())
            done = terminated or truncated
            agent.store_transition(
                obs_t, action_data["action"], reward, done, action_data["value"], action_data["logprob"]
            )
            obs = next_obs
            global_step += 1
            if done:
                obs, _ = env.reset()

        last_obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
        with torch.no_grad():
            last_value = agent.policy.get_value(last_obs_t)
        update_metrics = agent.update(last_value)
        logger.log_metrics(update_metrics, global_step, prefix="train")
        logger.flush()

        if global_step % cfg["logging"]["checkpoint_interval"] == 0:
            ckpt_path = checkpoint_dir / "latest.pt"
            torch.save({"model_state": agent.policy.state_dict()}, ckpt_path)

        if global_step % cfg["logging"]["eval_interval"] == 0:
            eval_metrics = evaluate_policy(
                env, agent, cfg["logging"]["eval_episodes"], device=device
            )
            logger.log_metrics(eval_metrics, global_step, prefix="eval")

    ckpt_path = checkpoint_dir / "final.pt"
    torch.save({"model_state": agent.policy.state_dict()}, ckpt_path)
    logger.close()
    env.close()


if __name__ == "__main__":
    main()
