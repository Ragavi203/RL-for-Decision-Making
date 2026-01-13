from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim

from rl_dm.ppo.buffer import RolloutBuffer
from rl_dm.ppo.networks import ActorCritic


@dataclass
class PPOConfig:
    update_epochs: int
    minibatch_size: int
    gamma: float
    gae_lambda: float
    clip_coef: float
    ent_coef: float
    vf_coef: float
    max_grad_norm: float
    learning_rate: float
    target_kl: float
    normalize_adv: bool = True
    value_clip: bool = True
    reward_scale: float = 1.0


class PPOAgent:
    def __init__(self, obs_space: gym.Space, action_space: gym.Space, config: PPOConfig, device: torch.device, buffer_size: int):
        assert isinstance(action_space, gym.spaces.Box), "Continuous Box action space required"
        obs_dim = int(obs_space.shape[0])
        act_dim = int(action_space.shape[0])
        self.config = config
        self.device = device
        self.policy = ActorCritic(obs_dim, act_dim).to(device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=config.learning_rate)
        self.buffer = RolloutBuffer(
            obs_shape=(obs_dim,),
            action_shape=(act_dim,),
            size=buffer_size,
            device=device,
        )
        self.action_low = torch.as_tensor(action_space.low, device=device, dtype=torch.float32)
        self.action_high = torch.as_tensor(action_space.high, device=device, dtype=torch.float32)

    def select_action(self, obs: torch.Tensor) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            action, logprob, value = self.policy.act(obs)
        # Clip to env bounds for stability.
        action_clipped = torch.max(torch.min(action, self.action_high), self.action_low)
        return {"action": action_clipped, "logprob": logprob, "value": value}

    def store_transition(self, obs: torch.Tensor, action: torch.Tensor, reward: float, done: bool, value: torch.Tensor, logprob: torch.Tensor) -> None:
        scaled_reward = reward * self.config.reward_scale
        self.buffer.add(obs, action, scaled_reward, done, value, logprob)

    def update(self, last_value: torch.Tensor) -> Dict[str, float]:
        self.buffer.compute_returns_advantages(last_value, self.config.gamma, self.config.gae_lambda)
        metrics = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "kl": 0.0}
        num_updates = 0

        for _ in range(self.config.update_epochs):
            for obs_b, act_b, old_logprobs_b, adv_b, ret_b, value_b in self.buffer.get(
                self.config.minibatch_size
            ):
                if self.config.normalize_adv:
                    adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)

                new_logprobs, entropy, new_values = self.policy.evaluate_actions(obs_b, act_b)
                logratio = new_logprobs - old_logprobs_b
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean().item()
                if approx_kl > self.config.target_kl:
                    metrics["kl"] = approx_kl
                    self.buffer.clear()
                    return metrics

                pg_loss1 = -adv_b * ratio
                pg_loss2 = -adv_b * torch.clamp(ratio, 1 - self.config.clip_coef, 1 + self.config.clip_coef)
                policy_loss = torch.max(pg_loss1, pg_loss2).mean()

                if self.config.value_clip:
                    value_pred_clipped = value_b + (new_values - value_b).clamp(
                        -self.config.clip_coef, self.config.clip_coef
                    )
                    value_losses = (new_values - ret_b).pow(2)
                    value_losses_clipped = (value_pred_clipped - ret_b).pow(2)
                    value_loss = 0.5 * torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = 0.5 * (ret_b - new_values).pow(2).mean()

                entropy_loss = entropy.mean()
                loss = policy_loss + self.config.vf_coef * value_loss - self.config.ent_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

                metrics["policy_loss"] += float(policy_loss.item())
                metrics["value_loss"] += float(value_loss.item())
                metrics["entropy"] += float(entropy_loss.item())
                metrics["kl"] = approx_kl
                num_updates += 1

        if num_updates > 0:
            for k in metrics:
                metrics[k] /= num_updates
        self.buffer.clear()
        return metrics
