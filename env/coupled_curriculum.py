"""Coupled resource + observation curriculum for main-track NeurIPS training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from env.resource_curriculum import regime_to_constraints, sample_resource_regime


@dataclass(frozen=True)
class CoupledConstraintSample:
    """One episode's coupled resource and observation constraints."""

    regime: str
    resource_constraints: Dict[str, Any]
    observation_constraints: Dict[str, Any]


# Main-track curriculum: joint stress under infrastructure-limited care.
COUPLED_CURRICULA: Dict[str, Dict[str, Any]] = {
    "main_track": {
        "resource_curriculum": "mixed_resource",
        "resource_regimes": ["R0", "R80", "R1", "R40", "R2"],
        "observation_availability": [1.0, 0.75, 0.5, 0.25],
        "observation_weights": [0.25, 0.25, 0.30, 0.20],
        "mask_mode": "derived",
        "mask_fill": "unknown",
    },
    "resource_only": {
        "resource_curriculum": "mixed_resource",
        "resource_regimes": ["R0", "R80", "R1", "R40", "R2"],
        "observation_availability": [1.0],
        "observation_weights": [1.0],
        "mask_mode": "derived",
        "mask_fill": "unknown",
    },
    "observation_only": {
        "resource_curriculum": "full_resource",
        "resource_regimes": ["R0"],
        "observation_availability": [1.0, 0.75, 0.5, 0.25],
        "observation_weights": [0.25, 0.25, 0.30, 0.20],
        "mask_mode": "derived",
        "mask_fill": "unknown",
    },
}


def _normalize_weights(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    total = float(arr.sum())
    if total <= 0:
        return np.ones(len(arr), dtype=np.float64) / max(len(arr), 1)
    return arr / total


def sample_observation_availability(
    curriculum: str,
    *,
    seed: Optional[int] = None,
    availability: Optional[Sequence[float]] = None,
    weights: Optional[Sequence[float]] = None,
) -> float:
    """Sample observation availability for one training episode."""
    spec = COUPLED_CURRICULA.get(curriculum, {})
    pool = list(availability or spec.get("observation_availability") or [1.0])
    w = _normalize_weights(weights or spec.get("observation_weights") or [1.0] * len(pool))
    rng = np.random.default_rng(seed)
    return float(rng.choice(pool, p=w))


def sample_coupled_constraints(
    curriculum: str = "main_track",
    *,
    seed: Optional[int] = None,
    resource_regimes: Optional[Sequence[str]] = None,
) -> CoupledConstraintSample:
    """
    Sample coupled resource regime and partial-observability setting.

    Used during training so policies see the same coupled stress as evaluation.
    """
    spec = COUPLED_CURRICULA.get(curriculum, COUPLED_CURRICULA["main_track"])
    resource_key = spec.get("resource_curriculum", "mixed_resource")
    regimes = list(resource_regimes or spec.get("resource_regimes") or ["R0"])

    regime = sample_resource_regime(resource_key, seed=seed, regimes=regimes)
    ep_seed = None if seed is None else int(seed) + 1
    availability = sample_observation_availability(curriculum, seed=ep_seed)

    obs_enabled = availability < 1.0
    observation_constraints = {
        "enabled": obs_enabled,
        "availability": availability,
        "mask_mode": spec.get("mask_mode", "derived"),
        "mask_fill": spec.get("mask_fill", "unknown"),
    }

    return CoupledConstraintSample(
        regime=regime,
        resource_constraints=regime_to_constraints(regime),
        observation_constraints=observation_constraints,
    )


def observation_constraints_from_availability(
    availability: float,
    *,
    mask_mode: str = "derived",
    mask_fill: str = "unknown",
) -> Dict[str, Any]:
    """Build eval-time observation constraint dict."""
    availability = float(availability)
    return {
        "enabled": availability < 1.0,
        "availability": availability,
        "mask_mode": mask_mode,
        "mask_fill": mask_fill,
    }
