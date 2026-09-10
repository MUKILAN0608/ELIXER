"""Tests for ELIXIR-PINN modules."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from pinn.constraints import PhysiologicalBounds, action_onehot, boundary_violation_rate, physics_violation_rate
from pinn.physics import combined_pinn_loss, data_loss
from pinn.residual import ACTION_DIM, STATE_DIM, PureNeuralTransitionModel, ResidualTransitionModel
from pinn.state_reconstruction import PINNStateReconstructor
from pinn.uncertainty import MCDropoutUncertainty
from safety.physics_shield import PhysicsAwareShield, PINNShieldedPolicy
from safety.uncertainty_shield import UncertaintyShield, UncertaintyShieldedPolicy


pytest.importorskip("torch")
import torch

from pinn.model import ELIXIRPINN


@pytest.fixture
def sample_state():
    return np.array([90, 100, 96, 2.0, 5.0, 14, 50, 0.2, 0.8, 0.7, 1.1, 0.15], dtype=np.float32)


@pytest.fixture
def pinn():
    return ELIXIRPINN()


def test_pinn_forward_pass(pinn, sample_state):
    nxt, var, u = pinn.predict(sample_state, action=1)
    assert nxt.shape == (STATE_DIM,)
    assert var.shape == (STATE_DIM,)
    assert u >= 0.0


def test_physics_residual_loss(sample_state):
    nxt = sample_state + 0.01
    lv = combined_pinn_loss(nxt, nxt, sample_state, nxt)
    assert lv["L_phys"] >= 0.0
    assert lv["total"] >= 0.0


def test_boundary_constraints(sample_state):
    bounds = PhysiologicalBounds.default()
    bad = sample_state.copy()
    bad[2] = 150.0
    assert bounds.violation_mask(bad).any()
    clipped = bounds.clip(bad)
    assert not bounds.violation_mask(clipped).any()


def test_residual_dynamics():
    model = ResidualTransitionModel()
    st = torch.randn(4, STATE_DIM)
    ah = torch.zeros(4, ACTION_DIM)
    ah[:, 0] = 1.0
    out = model(st, ah)
    assert out.shape == (4, STATE_DIM)


def test_pure_neural_dynamics():
    model = PureNeuralTransitionModel()
    st = torch.randn(2, STATE_DIM)
    ah = torch.zeros(2, ACTION_DIM)
    out = model(st, ah)
    assert out.shape == (2, STATE_DIM)


def test_uncertainty_output(pinn, sample_state):
    mean, var = pinn.uncertainty.predict(sample_state, action=0)
    assert mean.shape == (STATE_DIM,)
    assert var.shape == (STATE_DIM,)
    assert np.all(var >= 0)


def test_state_reconstruction(sample_state):
    recon = PINNStateReconstructor()
    recon.update(sample_state, 0)
    est = recon.reconstruct()
    assert est.shape == (STATE_DIM,)


def test_physics_shield_feasibility(pinn, sample_state):
    shield = PhysicsAwareShield(pinn=pinn)
    feasible = shield.feasible_actions(sample_state)
    assert len(feasible) >= 1
    assert all(0 <= a < ACTION_DIM for a in feasible)


def test_physics_shielded_policy(pinn, sample_state):
    class DummyPolicy:
        def predict(self, state, deterministic=True):
            return 3, None

    wrapped = PINNShieldedPolicy(DummyPolicy(), PhysicsAwareShield(pinn=pinn))
    action, _ = wrapped.predict(sample_state)
    assert 0 <= action < ACTION_DIM


def test_uncertainty_shield(pinn, sample_state):
    shield = UncertaintyShield(pinn=pinn)
    action = shield.filter_action(sample_state, 2)
    assert 0 <= action < ACTION_DIM


def test_uncertainty_shielded_policy(pinn, sample_state):
    class DummyPolicy:
        def predict(self, state, deterministic=True):
            return 4, None

    wrapped = UncertaintyShieldedPolicy(DummyPolicy(), UncertaintyShield(pinn=pinn))
    action, _ = wrapped.predict(sample_state)
    assert 0 <= action < ACTION_DIM


def test_checkpoint_save_load(pinn, sample_state):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pinn.pt"
        pinn.save(str(path))
        pinn2 = ELIXIRPINN()
        pinn2.load(str(path))
        if pinn.residual is not None and pinn2.residual is not None:
            for p1, p2 in zip(pinn.residual.parameters(), pinn2.residual.parameters()):
                assert torch.allclose(p1, p2)


def test_collect_transitions():
    states, actions, next_states = ELIXIRPINN.collect_transitions(n_episodes=2, max_steps=5, seed=0)
    assert len(states) == len(actions) == len(next_states)
    assert states.shape[1] == STATE_DIM


def test_data_loss():
    assert data_loss(np.ones(3), np.ones(3)) == 0.0


def test_physics_violation_rate(sample_state):
    rate = physics_violation_rate(sample_state, sample_state, action=0)
    assert 0.0 <= rate <= 1.0


def test_boundary_violation_rate(sample_state):
    rate = boundary_violation_rate(np.stack([sample_state]))
    assert rate == 0.0
