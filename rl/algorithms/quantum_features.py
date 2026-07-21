"""Belief Transformer + Quantum hybrid feature extractor for Stable-Baselines3."""

from __future__ import annotations

from typing import Optional

import gymnasium as gym
import numpy as np
import torch as th
import torch.nn as nn

from quantum.layer import QuantumLayer
from rl.agent import BeliefTransformer

try:
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
except ImportError:
    BaseFeaturesExtractor = nn.Module


class TransformerQuantumFeaturesExtractor(BaseFeaturesExtractor):
    """
    SB3 feature extractor: temporal Belief Transformer → quantum variational layer → fusion MLP.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Box,
        features_dim: int = 128,
        seq_len: int = 4,
        nhead: int = 4,
        n_layers: int = 1,
        n_qubits: int = 4,
        quantum_layers: int = 3,
    ):
        obs_dim = int(np.prod(observation_space.shape))
        if obs_dim % seq_len != 0:
            raise ValueError(
                f"Observation dim {obs_dim} must be divisible by seq_len {seq_len}"
            )
        state_dim = obs_dim // seq_len

        super().__init__(observation_space, features_dim)

        self.seq_len = seq_len
        self.state_dim = state_dim
        self.n_qubits = n_qubits

        self.belief_transformer = BeliefTransformer(
            state_dim=state_dim,
            d_model=features_dim,
            nhead=nhead,
            layers=n_layers,
        )
        self.belief_to_qubits = nn.Linear(features_dim, n_qubits)
        self.quantum = QuantumLayer(n_qubits=n_qubits, n_layers=quantum_layers)
        self.fusion = nn.Sequential(
            nn.Linear(n_qubits, features_dim),
            nn.ReLU(),
        )
        self.attention_cache: Optional[th.Tensor] = None

    def forward(self, observations: th.Tensor) -> th.Tensor:
        if observations.dim() == 1:
            observations = observations.unsqueeze(0)
        batch_size = observations.shape[0]

        if observations.dim() == 2 and observations.shape[1] == self.state_dim * self.seq_len:
            seq = observations.view(batch_size, self.seq_len, self.state_dim)
        elif observations.dim() == 3:
            seq = observations
        else:
            seq = observations.unsqueeze(1).expand(-1, self.seq_len, -1)

        belief = self.belief_transformer(seq)
        self.attention_cache = belief.detach()

        q_input = self.belief_to_qubits(belief)
        q_features = self.quantum(q_input)
        return self.fusion(q_features)
