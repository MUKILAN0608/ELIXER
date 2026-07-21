"""Neuro-symbolic + Quantum hybrid feature extractors for Stable-Baselines3."""

from __future__ import annotations

from typing import Optional

import gymnasium as gym
import numpy as np
import torch as th
import torch.nn as nn

from quantum.layer import QuantumLayer
from rl.agent import BeliefTransformer
from symbolic.neuro_symbolic_encoder import NeuroSymbolicEncoder

try:
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
except ImportError:
    BaseFeaturesExtractor = nn.Module


def _unpack_sequence(observations: th.Tensor, seq_len: int, state_dim: int) -> th.Tensor:
    if observations.dim() == 1:
        observations = observations.unsqueeze(0)
    batch_size = observations.shape[0]
    if observations.dim() == 2 and observations.shape[1] == state_dim * seq_len:
        return observations.view(batch_size, seq_len, state_dim)
    if observations.dim() == 3:
        return observations
    return observations.unsqueeze(1).expand(-1, seq_len, -1)


class NeuroSymbolicFeaturesExtractor(BaseFeaturesExtractor):
    """Belief Transformer + neuro-symbolic clinical rule encoder."""

    def __init__(
        self,
        observation_space: gym.spaces.Box,
        features_dim: int = 128,
        seq_len: int = 4,
        nhead: int = 4,
        n_layers: int = 1,
        symbolic_dim: int = 32,
    ):
        obs_dim = int(np.prod(observation_space.shape))
        if obs_dim % seq_len != 0:
            raise ValueError(f"Observation dim {obs_dim} must be divisible by seq_len {seq_len}")
        state_dim = obs_dim // seq_len
        super().__init__(observation_space, features_dim)

        self.seq_len = seq_len
        self.state_dim = state_dim
        self.belief_transformer = BeliefTransformer(
            state_dim=state_dim, d_model=features_dim, nhead=nhead, layers=n_layers
        )
        self.symbolic = NeuroSymbolicEncoder(state_dim=state_dim, symbolic_dim=symbolic_dim)
        self.fusion = nn.Sequential(
            nn.Linear(features_dim + symbolic_dim, features_dim),
            nn.ReLU(),
        )
        self.attention_cache: Optional[th.Tensor] = None
        self.symbolic_cache: Optional[th.Tensor] = None

    def forward(self, observations: th.Tensor) -> th.Tensor:
        seq = _unpack_sequence(observations, self.seq_len, self.state_dim)
        belief = self.belief_transformer(seq)
        latest_state = seq[:, -1, :]
        symbolic = self.symbolic(latest_state)
        self.attention_cache = belief.detach()
        self.symbolic_cache = symbolic.detach()
        return self.fusion(th.cat([belief, symbolic], dim=-1))


class NeuroSymbolicQuantumFeaturesExtractor(BaseFeaturesExtractor):
    """
    Full hybrid pipeline:
    Belief Transformer → Neuro-Symbolic Rule Encoder → PennyLane VQC → Fusion MLP
    """

    def __init__(
        self,
        observation_space: gym.spaces.Box,
        features_dim: int = 128,
        seq_len: int = 4,
        nhead: int = 4,
        n_layers: int = 1,
        symbolic_dim: int = 32,
        n_qubits: int = 4,
        quantum_layers: int = 3,
    ):
        obs_dim = int(np.prod(observation_space.shape))
        if obs_dim % seq_len != 0:
            raise ValueError(f"Observation dim {obs_dim} must be divisible by seq_len {seq_len}")
        state_dim = obs_dim // seq_len
        super().__init__(observation_space, features_dim)

        self.seq_len = seq_len
        self.state_dim = state_dim
        self.n_qubits = n_qubits

        self.belief_transformer = BeliefTransformer(
            state_dim=state_dim, d_model=features_dim, nhead=nhead, layers=n_layers
        )
        self.symbolic = NeuroSymbolicEncoder(state_dim=state_dim, symbolic_dim=symbolic_dim)
        fusion_in = features_dim + symbolic_dim
        self.neural_to_qubits = nn.Linear(fusion_in, n_qubits)
        self.quantum = QuantumLayer(n_qubits=n_qubits, n_layers=quantum_layers)
        self.fusion = nn.Sequential(
            nn.Linear(n_qubits + symbolic_dim, features_dim),
            nn.ReLU(),
        )
        self.attention_cache: Optional[th.Tensor] = None
        self.symbolic_cache: Optional[th.Tensor] = None

    def forward(self, observations: th.Tensor) -> th.Tensor:
        seq = _unpack_sequence(observations, self.seq_len, self.state_dim)
        belief = self.belief_transformer(seq)
        latest_state = seq[:, -1, :]
        symbolic = self.symbolic(latest_state)
        self.attention_cache = belief.detach()
        self.symbolic_cache = symbolic.detach()

        hybrid = th.cat([belief, symbolic], dim=-1)
        q_input = self.neural_to_qubits(hybrid)
        q_features = self.quantum(q_input)
        return self.fusion(th.cat([q_features, symbolic], dim=-1))
