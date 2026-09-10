"""Tests for research experiment configuration."""

from pathlib import Path

import pytest

from config.experiment import ELIXIRConfig
from experiments.env_factory import make_env_factory, resolve_resource_constraints, resolve_observation_constraints


EXPERIMENT_CONFIGS = [
    "config/experiments/baseline.yaml",
    "config/experiments/resource_full.yaml",
    "config/experiments/observation_100.yaml",
    "config/experiments/observation_delay.yaml",
    "config/experiments/observation_mask_validation.yaml",
    "config/experiments/safety_ablation.yaml",
    "config/experiments/component_ablation.yaml",
    "config/experiments/distribution_shift.yaml",
    "config/experiments/cross_scenario.yaml",
    "config/experiments/multiseed.yaml",
    "config/experiments/pareto_analysis.yaml",
    "config/experiments/failure_analysis.yaml",
    "config/experiments/resource_aware_eval.yaml",
    "config/experiments/reward_ablation.yaml",
    "config/experiments/neurips_primary.yaml",
    "config/experiments/neurips_main_track.yaml",
    "config/experiments/safety_stress_test.yaml",
    "config/experiments/fair_rl_baselines.yaml",
    "config/experiments/resource_degradation_curve.yaml",
    "config/experiments/resource_obs_factorial.yaml",
    "config/experiments/safety_stress_enhanced.yaml",
    "config/experiments/trajectory_failure_analysis.yaml",
]


@pytest.mark.parametrize("config_path", EXPERIMENT_CONFIGS)
def test_experiment_configs_load(config_path):
    root = Path(__file__).resolve().parent.parent
    path = root / config_path
    assert path.exists(), f"Missing {config_path}"
    config = ELIXIRConfig.from_yaml(str(path))
    assert config.seed >= 0
    assert config.max_steps > 0


def test_resource_regime_resolution():
    config = ELIXIRConfig(resource_regime="R1")
    resolved = resolve_resource_constraints(config)
    assert resolved["enabled"] is True
    assert resolved["blood_budget"]["value"] == 60


def test_canonical_protocol_loads():
    root = Path(__file__).resolve().parent.parent
    path = root / "config/protocols/main_track.yaml"
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert "rc_safe_ppo" in text
    assert "7777" in text


def test_observation_full_availability_disables_masking():
    config = ELIXIRConfig(observation_availability=1.0)
    resolved = resolve_observation_constraints(config)
    assert resolved["enabled"] is False
    assert resolved["availability"] == 1.0


def test_observation_partial_enables_masking():
    config = ELIXIRConfig(observation_availability=0.5)
    resolved = resolve_observation_constraints(config)
    assert resolved["enabled"] is True
    assert resolved["availability"] == 0.5


def test_env_factory_creates_env():
    config = ELIXIRConfig(seed=42, resource_regime="R2", observation_availability=0.75)
    env = make_env_factory(config)()
    obs, _ = env.reset(seed=42)
    assert obs.shape == (12,)
