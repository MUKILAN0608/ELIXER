"""Tests for resource and observation constraints."""

import numpy as np
import pytest

from env.constraints import (
    ObservationMaskManager,
    ObservationConstraintConfig,
    ResourceBudgetManager,
    ResourceConstraintConfig,
    RESOURCE_REGIMES,
)
from env.trauma_env import TraumaEnv


def test_resource_regimes_defined():
    assert {"R0", "R1", "R2"}.issubset(set(RESOURCE_REGIMES.keys()))
    assert RESOURCE_REGIMES["R2"].blood_budget["value"] < RESOURCE_REGIMES["R0"].blood_budget["value"]
    assert RESOURCE_REGIMES["R80"].blood_budget["value"] == 80


def test_resource_exhaustion_blocks_high_actions():
    cfg = ResourceConstraintConfig(
        enabled=True,
        blood_budget={"mode": "absolute", "value": 1},
        fluid_budget={"mode": "absolute", "value": 500},
        intervention_budget={"mode": "absolute", "value": 1},
    )
    mgr = ResourceBudgetManager(cfg)
    action, info = mgr.apply(5)
    assert action < 5
    assert info["resource_downgraded"] or info["resource_blocked"]
    mgr.record(action)
    action2, info2 = mgr.apply(5)
    assert action2 == 0
    assert info2["resource_blocked"]


def test_resource_never_exceeds_budget():
    cfg = ResourceConstraintConfig(
        enabled=True,
        blood_budget={"mode": "percentage", "value": 30},
        fluid_budget={"mode": "percentage", "value": 30},
        intervention_budget={"mode": "percentage", "value": 30},
    )
    env = TraumaEnv(seed=42, resource_constraints=cfg)
    env.reset(seed=42)
    for _ in range(120):
        _, _, term, trunc, info = env.step(5)
        assert info["blood_used"] <= info["blood_budget"] + 1e-6
        assert info["fluid_used"] <= info["fluid_budget"] + 1e-6
        if term or trunc:
            break


def test_observation_masking_deterministic():
    cfg = ObservationConstraintConfig(enabled=True, availability=0.5, mask_fill="zero")
    m1 = ObservationMaskManager(cfg)
    m2 = ObservationMaskManager(cfg)
    m1.reset(seed=42)
    m2.reset(seed=42)
    state = np.arange(12, dtype=np.float32)
    obs1, _ = m1.process(state)
    obs2, _ = m2.process(state)
    np.testing.assert_array_equal(obs1, obs2)
    assert np.count_nonzero(obs1) <= 6


def test_observation_delay():
    low = np.array([0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    high = np.array([200, 220, 100, 20, 50, 15, 300, 5, 1, 1, 5, 1], dtype=np.float32)
    fill = (low + high) / 2.0
    cfg = ObservationConstraintConfig(enabled=True, availability=1.0, delay_steps=2, mask_fill="unknown")
    mgr = ObservationMaskManager(cfg, obs_low=low, obs_high=high)
    mgr.reset(seed=0)
    s0 = np.ones(12, dtype=np.float32)
    s1 = np.full(12, 2.0, dtype=np.float32)
    s2 = np.full(12, 3.0, dtype=np.float32)
    obs0, _ = mgr.process(s0)
    obs1, _ = mgr.process(s1)
    obs2, _ = mgr.process(s2)
    np.testing.assert_array_almost_equal(obs0, fill)
    np.testing.assert_array_almost_equal(obs1, fill)
    np.testing.assert_array_equal(obs2, s0)


def test_derived_mask_hides_mortality_risk():
    cfg = ObservationConstraintConfig(
        enabled=True, availability=1.0, mask_mode="derived", mask_fill="unknown",
    )
    low = np.zeros(12, dtype=np.float32)
    high = np.ones(12, dtype=np.float32)
    mgr = ObservationMaskManager(cfg, obs_low=low, obs_high=high)
    mgr.reset(seed=42)
    state = np.arange(12, dtype=np.float32)
    masked, info = mgr.process(state)
    assert 11 in info["always_hidden_dims"]
    assert masked[11] == 0.5  # mid-range fill
    assert masked[10] == 0.5


def test_trauma_env_partial_observation():
    env = TraumaEnv(
        seed=42,
        observation_constraints={"enabled": True, "availability": 0.5},
    )
    obs, info = env.reset(seed=42)
    assert obs.shape == (12,)
    assert "visible_observation_dims" in info
    assert len(info["visible_observation_dims"]) == 6
