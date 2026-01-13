from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import torch
import yaml

# Ensure local package is importable when running as a script.
import sys
from pathlib import Path as _Path
sys.path.append(str(_Path(__file__).resolve().parents[1]))

from rl_dm.envs.multi_env import AdversarialEnvConfig, AdversarialOptimizationEnv
from rl_dm.ppo.ppo_agent import PPOAgent, PPOConfig
from rl_dm.utils import TensorboardLogger, resolve_device, set_seed


def load_config(path: str) -> Dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def make_env(cfg: Dict) -> AdversarialOptimizationEnv:
    env_cfg = AdversarialEnvConfig(
        dims=cfg["env"]["dims"],
        max_steps=cfg["env"]["max_steps"],
        target_scale=cfg["env"]["target_scale"],
        adversary_scale=cfg["env"]["adversary_scale"],
        action_noise=cfg["env"]["action_noise"],
        dense_reward=cfg["env"]["dense_reward"],
        potential_weight=cfg["env"]["potential_weight"],
        seed=cfg["env"]["seed"],
    )
    return AdversarialOptimizationEnv(env_cfg)


def evaluate_policies(env: AdversarialOptimizationEnv, protagonist: PPOAgent, adversary: PPOAgent, episodes: int, device: torch.device) -> Dict[str, float]:
    protagonist_returns = []
    adversary_returns = []
    for _ in range(episodes):
        obs_dict, _ = env.reset()
        done = False
        truncated = False
        p_ret = 0.0
        a_ret = 0.0
        while not (done or truncated):
            obs_p = torch.tensor(obs_dict["protagonist"], dtype=torch.float32, device=device)
            obs_a = torch.tensor(obs_dict["adversary"], dtype=torch.float32, device=device)
            with torch.no_grad():
                mean_p, _ = protagonist.policy.forward(obs_p)
                mean_a, _ = adversary.policy.forward(obs_a)
            act_p = torch.max(torch.min(mean_p, protagonist.action_high), protagonist.action_low)
            act_a = torch.max(torch.min(mean_a, adversary.action_high), adversary.action_low)
            obs_dict, reward_dict, done, truncated, _ = env.step(
                act_p.cpu().numpy(), act_a.cpu().numpy()
            )
            p_ret += reward_dict["protagonist"]
            a_ret += reward_dict["adversary"]
        protagonist_returns.append(p_ret)
        adversary_returns.append(a_ret)
    return {
        "protagonist_return": float(sum(protagonist_returns) / max(1, len(protagonist_returns))),
        "adversary_return": float(sum(adversary_returns) / max(1, len(adversary_returns))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/multi.yaml", help="Path to YAML config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg.get("device", "auto"))
    set_seed(cfg["env"].get("seed"))

    env = make_env(cfg)
    rollout_steps = cfg["train"]["rollout_steps"]
    total_steps = cfg["train"]["total_timesteps"]

    protagonist_cfg = PPOConfig(**cfg["protagonist"])
    adversary_cfg = PPOConfig(**cfg["adversary"])

    protagonist = PPOAgent(
        env.observation_space, env.action_space, protagonist_cfg, device, buffer_size=rollout_steps
    )
    adversary = PPOAgent(
        env.observation_space, env.action_space, adversary_cfg, device, buffer_size=rollout_steps
    )

    logger = TensorboardLogger(cfg["logging"]["log_dir"], cfg["logging"]["run_name"])
    logger.log_config(cfg)

    checkpoint_dir = Path(cfg["logging"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    obs_dict, _ = env.reset()

    while global_step < total_steps:
        for _ in range(rollout_steps):
            obs_p = torch.tensor(obs_dict["protagonist"], dtype=torch.float32, device=device)
            obs_a = torch.tensor(obs_dict["adversary"], dtype=torch.float32, device=device)

            act_p_data = protagonist.select_action(obs_p)
            act_a_data = adversary.select_action(obs_a)

            next_obs, rewards, terminated, truncated, info = env.step(
                act_p_data["action"].cpu().numpy(), act_a_data["action"].cpu().numpy()
            )
            done = terminated or truncated

            protagonist.store_transition(
                obs_p,
                act_p_data["action"],
                rewards["protagonist"],
                done,
                act_p_data["value"],
                act_p_data["logprob"],
            )
            adversary.store_transition(
                obs_a,
                act_a_data["action"],
                rewards["adversary"],
                done,
                act_a_data["value"],
                act_a_data["logprob"],
            )

            obs_dict = next_obs
            global_step += 1
            if done:
                obs_dict, _ = env.reset()

        last_obs = torch.tensor(obs_dict["protagonist"], dtype=torch.float32, device=device)
        with torch.no_grad():
            last_value_p = protagonist.policy.get_value(last_obs)
            last_value_a = adversary.policy.get_value(last_obs)

        p_metrics = protagonist.update(last_value_p)
        a_metrics = adversary.update(last_value_a)

        logger.log_metrics(p_metrics, global_step, prefix="protagonist")
        logger.log_metrics(a_metrics, global_step, prefix="adversary")
        logger.flush()

        if global_step % cfg["logging"]["checkpoint_interval"] == 0:
            torch.save(
                {"model_state": protagonist.policy.state_dict()},
                checkpoint_dir / "protagonist.pt",
            )
            torch.save(
                {"model_state": adversary.policy.state_dict()},
                checkpoint_dir / "adversary.pt",
            )

        if global_step % cfg["logging"]["eval_interval"] == 0:
            eval_metrics = evaluate_policies(
                env, protagonist, adversary, cfg["logging"]["eval_episodes"], device=device
            )
            logger.log_metrics(eval_metrics, global_step, prefix="eval")

    torch.save({"model_state": protagonist.policy.state_dict()}, checkpoint_dir / "protagonist_final.pt")
    torch.save({"model_state": adversary.policy.state_dict()}, checkpoint_dir / "adversary_final.pt")
    logger.close()
    env.close()


if __name__ == "__main__":
    main()
