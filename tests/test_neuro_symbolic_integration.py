"""Tests for neuro-symbolic + quantum hybrid integration."""

import numpy as np
import pytest
import torch

from rl.algorithms.adaptive_safe_ppo import AdaptiveSafePPO
from rl.algorithms.neuro_symbolic_quantum_features import (
    NeuroSymbolicFeaturesExtractor,
    NeuroSymbolicQuantumFeaturesExtractor,
)
from symbolic.rule_engine import ClinicalRuleEngine, evaluate_symbolic_features, symbolic_feature_dim


def test_clinical_rule_engine():
    engine = ClinicalRuleEngine()
    # Critical hypotension state
    state = np.array([50, 120, 85, 5, 3, 12, 0.5, 0.3, 0.5, 0.4, 1.5, 0.6], dtype=np.float32)
    evals = engine.evaluate_rules(state)
    assert any(ev.rule_id == "emergency_hypotension" and ev.fired for ev in evals)
    prior = engine.action_prior(state)
    assert prior.sum() == pytest.approx(1.0)


def test_symbolic_feature_vector():
    state = np.zeros(12, dtype=np.float32)
    feats = evaluate_symbolic_features(state)
    assert feats.shape[0] == symbolic_feature_dim()


def test_neuro_symbolic_extractor_forward():
    import gymnasium as gym

    seq_len, state_dim = 4, 12
    obs_dim = seq_len * state_dim
    obs_space = gym.spaces.Box(low=-np.ones(obs_dim), high=np.ones(obs_dim))
    extractor = NeuroSymbolicFeaturesExtractor(
        obs_space, features_dim=64, seq_len=seq_len, symbolic_dim=32
    )
    out = extractor(torch.randn(2, obs_dim))
    assert out.shape == (2, 64)


def test_neuro_symbolic_quantum_extractor_forward():
    import gymnasium as gym

    seq_len, state_dim = 4, 12
    obs_dim = seq_len * state_dim
    obs_space = gym.spaces.Box(low=-np.ones(obs_dim), high=np.ones(obs_dim))
    extractor = NeuroSymbolicQuantumFeaturesExtractor(
        obs_space,
        features_dim=64,
        seq_len=seq_len,
        n_qubits=4,
        quantum_layers=2,
        symbolic_dim=32,
    )
    out = extractor(torch.randn(2, obs_dim))
    assert out.shape == (2, 64)


def test_full_hybrid_agent_build_and_predict():
    agent = AdaptiveSafePPO(
        use_neuro_symbolic=True,
        use_quantum=True,
        transformer_seq_len=4,
        transformer_features_dim=64,
        transformer_layers=1,
        transformer_nhead=4,
        quantum_n_qubits=4,
        quantum_layers=2,
        symbolic_dim=32,
        n_steps=64,
        batch_size=32,
    ).build()
    obs, _ = agent.env.reset()
    assert len(obs) == 48
    action, _ = agent.predict(obs)
    assert 0 <= int(action) < 6
