"""Factory for constructing TraumaEnv from ELIXIRConfig."""

from __future__ import annotations

from typing import Callable, Optional

from config.experiment import ELIXIRConfig
from env.constraints import RESOURCE_REGIMES, ResourceConstraintConfig
from env.trauma_env import TraumaEnv


def resolve_resource_constraints(config: ELIXIRConfig) -> dict:
    if config.resource_regime and config.resource_regime in RESOURCE_REGIMES:
        regime = RESOURCE_REGIMES[config.resource_regime]
        return {
            "enabled": regime.enabled,
            "blood_budget": regime.blood_budget,
            "fluid_budget": regime.fluid_budget,
            "intervention_budget": regime.intervention_budget,
            "full_blood_budget": regime.full_blood_budget,
            "full_fluid_budget": regime.full_fluid_budget,
            "full_intervention_budget": regime.full_intervention_budget,
        }
    if config.resource_constraints:
        return dict(config.resource_constraints)
    return {"enabled": False}


def resolve_observation_constraints(config: ELIXIRConfig) -> dict:
    obs = dict(config.observation_constraints) if config.observation_constraints else {}
    if config.observation_availability is not None:
        avail = float(config.observation_availability)
        obs["availability"] = avail
        obs["enabled"] = avail < 1.0
    if obs.get("enabled") or (config.observation_availability is not None and float(config.observation_availability) < 1.0):
        obs.setdefault("enabled", True)
        obs.setdefault("delay_steps", 0)
    else:
        obs.setdefault("enabled", False)
    return obs


def make_env_factory(
    config: ELIXIRConfig,
    *,
    phenotype_preset: Optional[str] = None,
    scenario: Optional[str] = None,
    use_safety: Optional[bool] = None,
    seed: Optional[int] = None,
    stack_transformer_history: Optional[bool] = None,
) -> Callable[[], TraumaEnv]:
    resource_cfg = resolve_resource_constraints(config)
    observation_cfg = resolve_observation_constraints(config)
    safety = config.safety_enabled if use_safety is None else use_safety
    preset = phenotype_preset or config.phenotype_preset
    scen = scenario or config.scenario
    use_history = config.use_transformer if stack_transformer_history is None else stack_transformer_history
    seq_len = int(config.hyperparameters.get("transformer_seq_len", 4))
    reward_mode = getattr(config, "reward_mode", "full") or "full"

    def factory() -> TraumaEnv:
        env = TraumaEnv(
            max_steps=config.max_steps,
            seed=seed if seed is not None else config.seed,
            scenario=scen,
            severity=config.severity,
            phenotype_preset=preset,
            use_safety=safety,
            use_hierarchical_safety=config.use_hierarchical_safety,
            integrate_safety_reward=True,
            resource_constraints=resource_cfg,
            observation_constraints=observation_cfg,
            reward_mode=reward_mode,
        )
        if use_history:
            from rl.algorithms.transformer_policy import StateHistoryWrapper
            env = StateHistoryWrapper(env, seq_len=seq_len)
        return env

    return factory
