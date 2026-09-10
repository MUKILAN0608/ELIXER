"""Resource curriculum sampling for resource-aware RL training (Phase E)."""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from env.constraints import RESOURCE_REGIMES, ResourceConstraintConfig


TRAINING_CURRICULA = {
    "full_resource": ["R0"],
    "mixed_resource": ["R0", "R80", "R1", "R40", "R2"],
    "severe_resource": ["R1", "R40", "R2", "R20"],
}


def sample_resource_regime(
    curriculum: str,
    *,
    seed: Optional[int] = None,
    regimes: Optional[Sequence[str]] = None,
) -> str:
    """Sample a resource regime name for one training episode."""
    pool: List[str] = list(regimes) if regimes else list(TRAINING_CURRICULA.get(curriculum, ["R0"]))
    pool = [r for r in pool if r in RESOURCE_REGIMES]
    if not pool:
        return "R0"
    rng = np.random.default_rng(seed)
    return str(rng.choice(pool))


def regime_to_constraints(regime: str) -> dict:
    """Convert regime key to TraumaEnv resource_constraints dict."""
    cfg: ResourceConstraintConfig = RESOURCE_REGIMES.get(regime, RESOURCE_REGIMES["R0"])
    return {
        "enabled": cfg.enabled,
        "blood_budget": dict(cfg.blood_budget),
        "fluid_budget": dict(cfg.fluid_budget),
        "intervention_budget": dict(cfg.intervention_budget),
        "full_blood_budget": cfg.full_blood_budget,
        "full_fluid_budget": cfg.full_fluid_budget,
        "full_intervention_budget": cfg.full_intervention_budget,
    }
