"""Belief Transformer feature extractor for Stable-Baselines3 PPO."""

from __future__ import annotations

from collections import deque
from typing import Deque, Optional

import gymnasium as gym
import numpy as np
import torch as th
import torch.nn as nn
from gymnasium import spaces

from rl.agent import BeliefTransformer

try:
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
except ImportError:
    BaseFeaturesExtractor = nn.Module


class TransformerFeaturesExtractor(BaseFeaturesExtractor):
    """SB3-compatible feature extractor using BeliefTransformer temporal encoding."""

    def __init__(
        self,
        observation_space: gym.spaces.Box,
        features_dim: int = 128,
        seq_len: int = 8,
        nhead: int = 4,
        n_layers: int = 2,
    ):
        state_dim = int(np.prod(observation_space.shape))
        super().__init__(observation_space, features_dim)

        self.seq_len = seq_len
        self.state_dim = state_dim
        self.belief_transformer = BeliefTransformer(
            state_dim=state_dim,
            d_model=features_dim,
            nhead=nhead,
            layers=n_layers,
        )
        self.attention_cache: Optional[th.Tensor] = None

    def forward(self, observations: th.Tensor) -> th.Tensor:
        batch_size = observations.shape[0]

        if observations.dim() == 2 and observations.shape[1] == self.state_dim * self.seq_len:
            seq = observations.view(batch_size, self.seq_len, self.state_dim)
        elif observations.dim() == 3:
            seq = observations
        else:
            seq = observations.unsqueeze(1).expand(-1, self.seq_len, -1)

        belief = self.belief_transformer(seq)
        self.attention_cache = belief.detach()
        return belief


class StateHistoryWrapper(gym.ObservationWrapper):
    """Maintains state history and flattens for Transformer feature extraction."""

    def __init__(self, env: gym.Env, seq_len: int = 8):
        super().__init__(env)
        self.seq_len = seq_len
        state_dim = env.observation_space.shape[0]
        self.state_dim = state_dim
        self.history: Deque[np.ndarray] = deque(maxlen=seq_len)

        low = np.tile(env.observation_space.low, seq_len)
        high = np.tile(env.observation_space.high, seq_len)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

    def observation(self, obs: np.ndarray) -> np.ndarray:
        self.history.append(obs.astype(np.float32))
        while len(self.history) < self.seq_len:
            self.history.appendleft(obs.astype(np.float32))
        return np.concatenate(list(self.history), dtype=np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.history.clear()
        return self.observation(obs), info

    @property
    def attention_weights(self) -> Optional[list]:
        """Expose attention/belief weights for explainability."""
        return None
