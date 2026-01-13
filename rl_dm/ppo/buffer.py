from __future__ import annotations

from typing import Iterator, Tuple

import torch


class RolloutBuffer:
    """Minimal rollout buffer with GAE for PPO."""

    def __init__(self, obs_shape: Tuple[int, ...], action_shape: Tuple[int, ...], size: int, device: torch.device):
        self.size = size
        self.device = device
        self.obs = torch.zeros((size, *obs_shape), device=device)
        self.actions = torch.zeros((size, *action_shape), device=device)
        self.rewards = torch.zeros(size, device=device)
        self.dones = torch.zeros(size, device=device)
        self.values = torch.zeros(size, device=device)
        self.logprobs = torch.zeros(size, device=device)
        self.advantages = torch.zeros(size, device=device)
        self.returns = torch.zeros(size, device=device)
        self._ptr = 0
        self._full = False

    def add(self, obs: torch.Tensor, action: torch.Tensor, reward: float, done: bool, value: torch.Tensor, logprob: torch.Tensor) -> None:
        self.obs[self._ptr] = obs
        self.actions[self._ptr] = action
        self.rewards[self._ptr] = reward
        self.dones[self._ptr] = float(done)
        self.values[self._ptr] = value
        self.logprobs[self._ptr] = logprob
        self._ptr += 1
        if self._ptr >= self.size:
            self._full = True
            self._ptr = 0

    def compute_returns_advantages(self, last_value: torch.Tensor, gamma: float, gae_lambda: float) -> None:
        assert self._full, "Buffer not full when computing returns"
        last_adv = 0.0
        for t in reversed(range(self.size)):
            mask = 1.0 - self.dones[t]
            next_value = last_value if t == self.size - 1 else self.values[t + 1]
            delta = self.rewards[t] + gamma * next_value * mask - self.values[t]
            last_adv = delta + gamma * gae_lambda * mask * last_adv
            self.advantages[t] = last_adv
            self.returns[t] = self.advantages[t] + self.values[t]

    def get(self, batch_size: int) -> Iterator[Tuple[torch.Tensor, ...]]:
        assert self._full, "Buffer not full when sampling"
        idx = torch.randperm(self.size, device=self.device)
        for start in range(0, self.size, batch_size):
            end = start + batch_size
            batch_idx = idx[start:end]
            yield (
                self.obs[batch_idx],
                self.actions[batch_idx],
                self.logprobs[batch_idx],
                self.advantages[batch_idx],
                self.returns[batch_idx],
                self.values[batch_idx],
            )

    def clear(self) -> None:
        self._ptr = 0
        self._full = False
