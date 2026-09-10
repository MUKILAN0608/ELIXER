"""PINN-specific evaluation metrics (Phase 19)."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np


def shield_intervention_rate(interventions: int, total_actions: int) -> float:
    return interventions / max(total_actions, 1)


def robustness_degradation(nominal_mortality: float, stress_mortality: float) -> float:
    return stress_mortality - nominal_mortality


def resource_efficiency(survival_time: float, blood_usage: float, fluid_usage: float) -> float:
    consumption = blood_usage + fluid_usage / 1000.0
    if consumption <= 0:
        return 0.0
    return survival_time / consumption


def composite_pinn_metrics(
    mortality: float,
    survival_time: float,
    svr: float,
    pvr: float,
    pr: float,
    sir: float,
    u_cal: float,
    degradation: float,
) -> Dict[str, float]:
    """Report individual metrics — no arbitrary composite weighting."""
    return {
        "mortality": mortality,
        "survival_time": survival_time,
        "safety_violation_rate": svr,
        "physics_violation_rate": pvr,
        "physics_residual": pr,
        "shield_intervention_rate": sir,
        "uncertainty_calibration": u_cal,
        "robustness_degradation": degradation,
    }


def aggregate_episode_pinn_metrics(episodes: List[Dict]) -> Dict[str, float]:
    if not episodes:
        return {}
    keys = [
        "mortality_rate", "survival_time", "constraint_violations",
        "shield_intervention_rate", "physics_violation_rate", "physics_residual",
    ]
    out = {}
    for k in keys:
        vals = [e.get(k, e.get("metrics", {}).get(k, 0)) for e in episodes]
        out[k] = float(np.mean(vals)) if vals else 0.0
    out["mortality_rate"] = float(np.mean([float(e.get("died", False)) for e in episodes]))
    return out
