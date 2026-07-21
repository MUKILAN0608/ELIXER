"""Tests for quantum-hybrid Adaptive Safe PPO integration."""

import numpy as np
import pytest
import torch

from rl.algorithms.adaptive_safe_ppo import AdaptiveSafePPO
from rl.algorithms.quantum_features import TransformerQuantumFeaturesExtractor


def test_quantum_feature_extractor_forward():
    import gymnasium as gym
    from gymnasium import spaces

    seq_len = 4
    state_dim = 12
    obs_dim = seq_len * state_dim
    obs_space = spaces.Box(
        low=-np.ones(obs_dim, dtype=np.float32),
        high=np.ones(obs_dim, dtype=np.float32),
    )
    extractor = TransformerQuantumFeaturesExtractor(
        obs_space,
        features_dim=64,
        seq_len=seq_len,
        nhead=4,
        n_layers=1,
        n_qubits=4,
        quantum_layers=2,
    )
    batch = torch.randn(2, obs_dim)
    out = extractor(batch)
    assert out.shape == (2, 64)


def test_adaptive_safe_ppo_quantum_build():
    agent = AdaptiveSafePPO(
        use_quantum=True,
        transformer_seq_len=4,
        transformer_features_dim=64,
        transformer_layers=1,
        transformer_nhead=4,
        quantum_n_qubits=4,
        quantum_layers=2,
        n_steps=64,
        batch_size=32,
    ).build()
    obs, _ = agent.env.reset()
    assert len(obs) == 48
    action, _ = agent.predict(obs)
    assert 0 <= int(action) < 6


def test_quantum_requires_transformer_env():
    agent = AdaptiveSafePPO(use_quantum=True, transformer_seq_len=4).build()
    assert agent.use_transformer is True
    obs, _ = agent.env.reset()
    assert len(obs) == 48
