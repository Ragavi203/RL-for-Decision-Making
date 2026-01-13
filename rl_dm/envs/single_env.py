from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces


@dataclass
class SequentialEnvConfig:
    dims: int = 4
    max_steps: int = 64
    target_scale: float = 5.0
    action_noise: float = 0.05
    dense_reward: bool = True
    potential_weight: float = 0.5
    seed: int = 13


class SequentialOptimizationEnv(gym.Env):
    """
    Toy sequential optimization MDP.

    State: current point and fixed target vector (concatenated).
    Action: continuous delta applied to state (Box[-1, 1]).
    Reward: shaped improvement toward target with optional dense progress term.
    Episode ends when close to target or max_steps reached.
    """

    metadata = {"render_modes": []}

    def __init__(self, config: SequentialEnvConfig):
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(2 * config.dims,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(config.dims,),
            dtype=np.float32,
        )
        self.state = np.zeros(config.dims, dtype=np.float32)
        self.target = np.zeros(config.dims, dtype=np.float32)
        self.step_count = 0

    def _sample_target(self) -> np.ndarray:
        return self.rng.normal(loc=0.0, scale=self.cfg.target_scale, size=self.cfg.dims).astype(
            np.float32
        )

    def _potential(self, state: np.ndarray) -> float:
        # Potential is negative distance to target so improvements yield positive shaping rewards.
        return -float(np.linalg.norm(state - self.target))

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = self.rng.normal(loc=0.0, scale=1.0, size=self.cfg.dims).astype(np.float32)
        self.target = self._sample_target()
        self.step_count = 0
        obs = self._obs()
        info: Dict[str, Any] = {"distance": float(np.linalg.norm(self.state - self.target))}
        return obs, info

    def _obs(self) -> np.ndarray:
        return np.concatenate([self.state, self.target]).astype(np.float32)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.step_count += 1

        action = np.clip(action, self.action_space.low, self.action_space.high)
        noise = self.rng.normal(loc=0.0, scale=self.cfg.action_noise, size=self.cfg.dims).astype(
            np.float32
        )
        prev_state = self.state.copy()
        prev_distance = float(np.linalg.norm(prev_state - self.target))

        self.state = self.state + action + noise
        new_distance = float(np.linalg.norm(self.state - self.target))

        improvement = prev_distance - new_distance
        potential_delta = self._potential(self.state) - self._potential(prev_state)
        base_reward = -new_distance
        dense_reward = improvement if self.cfg.dense_reward else 0.0
        reward = base_reward + self.cfg.potential_weight * potential_delta + dense_reward
        reward -= 0.01 * float(np.linalg.norm(action))  # small control penalty

        terminated = new_distance < 0.1
        truncated = self.step_count >= self.cfg.max_steps

        info: Dict[str, Any] = {
            "distance": new_distance,
            "improvement": improvement,
            "potential_delta": potential_delta,
        }
        return self._obs(), float(reward), terminated, truncated, info

    def render(self) -> None:
        return None

    def close(self) -> None:
        return None
