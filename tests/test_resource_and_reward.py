"""Tests for resource curriculum and reward ablation modes."""

import numpy as np
import pytest

from config.experiment import ELIXIRConfig
from env.resource_curriculum import TRAINING_CURRICULA, regime_to_constraints, sample_resource_regime
from rl.reward import compute_reward, compute_reward_decomposition


def test_training_curricula_defined():
    assert "mixed_resource" in TRAINING_CURRICULA
    assert "R0" in TRAINING_CURRICULA["mixed_resource"]


def test_sample_resource_regime_deterministic():
    a = sample_resource_regime("mixed_resource", seed=42)
    b = sample_resource_regime("mixed_resource", seed=42)
    assert a == b


def test_regime_to_constraints_enables_budgets():
    cfg = regime_to_constraints("R2")
    assert cfg["enabled"] is True
    assert cfg["blood_budget"]["value"] == 30


def test_reward_modes_differ():
    state = np.array([90, 85, 94, 3.0, 2.0, 12, 50, 0.2, 0.5, 0.6, 0.8, 0.25], dtype=np.float32)
    full, _ = compute_reward(state, mode="full")
    sparse, _ = compute_reward(state, mode="sparse")
    survival, _ = compute_reward(state, mode="survival_only")
    assert not np.isclose(full, sparse)
    assert not np.isclose(full, survival)


def test_reward_decomposition_sums():
    state = np.array([90, 85, 94, 3.0, 2.0, 12, 50, 0.2, 0.5, 0.6, 0.8, 0.25], dtype=np.float32)
    decomp = compute_reward_decomposition(state, step=10, max_steps=120)
    assert "hemodynamic" in decomp
    assert "mortality_risk" in decomp
    assert "total" in decomp


def test_resource_aware_eval_config_loads():
    cfg = ELIXIRConfig.from_yaml("config/experiments/resource_aware_eval.yaml")
    assert cfg.experiment_type == "resource_aware_eval"


def test_reward_ablation_config_loads():
    cfg = ELIXIRConfig.from_yaml("config/experiments/reward_ablation.yaml")
    assert cfg.experiment_type == "reward_ablation"


def test_coupled_curriculum_sampling():
    from env.coupled_curriculum import COUPLED_CURRICULA, sample_coupled_constraints

    assert "main_track" in COUPLED_CURRICULA
    a = sample_coupled_constraints("main_track", seed=42)
    b = sample_coupled_constraints("main_track", seed=42)
    assert a.regime == b.regime
    assert a.observation_constraints["availability"] == b.observation_constraints["availability"]


def test_main_track_config_loads():
    cfg = ELIXIRConfig.from_yaml("config/train_main_track.yaml")
    assert cfg.algorithm == "main_track_rc_safe_ppo"
    assert cfg.training_coupled_curriculum == "main_track"


def test_neurips_main_track_experiment_config_loads():
    cfg = ELIXIRConfig.from_yaml("config/experiments/neurips_main_track.yaml")
    assert cfg.experiment_type == "neurips_main_track"
