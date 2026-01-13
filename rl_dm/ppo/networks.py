from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn
from torch.distributions import Normal


def mlp(input_dim: int, output_dim: int, hidden_sizes: Sequence[int], activation=nn.Tanh) -> nn.Sequential:
    layers = []
    prev = input_dim
    for h in hidden_sizes:
        layers.append(nn.Linear(prev, h))
        layers.append(activation())
        prev = h
    layers.append(nn.Linear(prev, output_dim))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes: Tuple[int, ...] = (64, 64)):
        super().__init__()
        self.policy_net = mlp(obs_dim, act_dim, hidden_sizes)
        self.value_net = mlp(obs_dim, 1, hidden_sizes)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = self.policy_net(obs)
        value = self.value_net(obs).squeeze(-1)
        return mean, value

    def get_dist(self, obs: torch.Tensor) -> Normal:
        mean, _ = self.forward(obs)
        std = torch.exp(self.log_std)
        return Normal(mean, std)

    def act(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self.get_dist(obs)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        _, value = self.forward(obs)
        return action, log_prob, value

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self.get_dist(obs)
        log_probs = dist.log_prob(actions).sum(-1)
        entropy = dist.entropy().sum(-1)
        _, value = self.forward(obs)
        return log_probs, entropy, value

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        _, value = self.forward(obs)
        return value
