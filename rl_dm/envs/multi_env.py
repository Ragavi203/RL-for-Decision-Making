from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces


@dataclass
class AdversarialEnvConfig:
    dims: int = 4
    max_steps: int = 64
    target_scale: float = 5.0
    adversary_scale: float = 0.5
    action_noise: float = 0.05
    dense_reward: bool = True
    potential_weight: float = 0.5
    seed: int = 21


class AdversarialOptimizationEnv:
    """
    Two-player zero-sum variant of the sequential optimization task.

    Protagonist tries to steer state to target; adversary pushes it away.
    Both see the same observation (state + target).
    """

    def __init__(self, config: AdversarialEnvConfig):
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(2 * config.dims,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(config.dims,), dtype=np.float32)
        self.state = np.zeros(config.dims, dtype=np.float32)
        self.target = np.zeros(config.dims, dtype=np.float32)
        self.step_count = 0

    def _sample_target(self) -> np.ndarray:
        return self.rng.normal(loc=0.0, scale=self.cfg.target_scale, size=self.cfg.dims).astype(
            np.float32
        )

    def _potential(self, state: np.ndarray) -> float:
        return -float(np.linalg.norm(state - self.target))

    def _obs(self) -> np.ndarray:
        return np.concatenate([self.state, self.target]).astype(np.float32)

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = self.rng.normal(loc=0.0, scale=1.0, size=self.cfg.dims).astype(np.float32)
        self.target = self._sample_target()
        self.step_count = 0
        obs = self._obs()
        info: Dict[str, Any] = {"distance": float(np.linalg.norm(self.state - self.target))}
        return {"protagonist": obs, "adversary": obs.copy()}, info

    def step(
        self, protagonist_action: np.ndarray, adversary_action: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], bool, bool, Dict[str, Any]]:
        self.step_count += 1

        protagonist_action = np.clip(
            protagonist_action, self.action_space.low, self.action_space.high
        )
        adversary_action = np.clip(adversary_action, self.action_space.low, self.action_space.high)

        noise = self.rng.normal(
            loc=0.0, scale=self.cfg.action_noise, size=self.cfg.dims
        ).astype(np.float32)
        prev_state = self.state.copy()
        prev_distance = float(np.linalg.norm(prev_state - self.target))

        # Protagonist moves toward target; adversary pushes away.
        self.state = (
            self.state
            + protagonist_action
            - self.cfg.adversary_scale * adversary_action
            + noise
        )
        new_distance = float(np.linalg.norm(self.state - self.target))

        improvement = prev_distance - new_distance
        potential_delta = self._potential(self.state) - self._potential(prev_state)
        base_reward = -new_distance
        dense_reward = improvement if self.cfg.dense_reward else 0.0
        protagonist_reward = (
            base_reward + self.cfg.potential_weight * potential_delta + dense_reward
        )
        protagonist_reward -= 0.01 * float(np.linalg.norm(protagonist_action))

        # Zero-sum: adversary gets the negative of protagonist reward.
        adversary_reward = -protagonist_reward

        terminated = new_distance < 0.1
        truncated = self.step_count >= self.cfg.max_steps

        info: Dict[str, Any] = {
            "distance": new_distance,
            "improvement": improvement,
            "potential_delta": potential_delta,
        }
        obs = self._obs()
        obs_dict = {"protagonist": obs, "adversary": obs.copy()}
        reward_dict = {"protagonist": float(protagonist_reward), "adversary": float(adversary_reward)}
        return obs_dict, reward_dict, terminated, truncated, info

    def close(self) -> None:
        return None
