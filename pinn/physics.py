"""Physics loss terms for ELIXIR-PINN."""

from __future__ import annotations

from typing import Dict

import numpy as np

from pinn.constraints import PhysiologicalBounds


def data_loss(pred: np.ndarray, target: np.ndarray) -> float:
    diff = np.asarray(pred, dtype=np.float32) - np.asarray(target, dtype=np.float32)
    return float(np.mean(diff ** 2))


def boundary_loss(states: np.ndarray, bounds: PhysiologicalBounds | None = None) -> float:
    bounds = bounds or PhysiologicalBounds.default()
    penalties = [bounds.boundary_penalty(s) for s in states]
    return float(np.mean(penalties)) if penalties else 0.0


def consistency_loss(sim_next: np.ndarray, pinn_next: np.ndarray) -> float:
    """Consistency between simulator transition and PINN prediction."""
    diff = np.asarray(sim_next, dtype=np.float32) - np.asarray(pinn_next, dtype=np.float32)
    return float(np.mean(diff ** 2))


def physics_residual_loss(
    prev_state: np.ndarray,
    next_state: np.ndarray,
    bounds: PhysiologicalBounds | None = None,
) -> float:
    """
    Constraint-based physics residual (no invented PDEs).
    Penalizes impossible physiological jumps.
    """
    bounds = bounds or PhysiologicalBounds.default()
    s0 = np.asarray(prev_state, dtype=np.float32)
    s1 = np.asarray(next_state, dtype=np.float32)
    residual = 0.0
    # Lactate should not decrease unrealistically fast (>5 per step without justification)
    if s1[3] < s0[3] - 5.0:
        residual += (s0[3] - 5.0 - s1[3]) ** 2
    # BP change bounded per step (hemodynamic inertia)
    if abs(s1[0] - s0[0]) > 80.0:
        residual += (abs(s1[0] - s0[0]) - 80.0) ** 2
    residual += bounds.boundary_penalty(s1)
    return float(residual)


def combined_pinn_loss(
    pred: np.ndarray,
    target: np.ndarray,
    prev_state: np.ndarray,
    sim_next: np.ndarray,
    weights: Dict[str, float] | None = None,
) -> Dict[str, float]:
    w = weights or {
        "data": 1.0,
        "phys": 0.25,
        "boundary": 0.5,
        "consistency": 0.25,
    }
    l_data = data_loss(pred, target)
    l_phys = physics_residual_loss(prev_state, pred)
    l_bound = boundary_loss(np.expand_dims(pred, 0))
    l_cons = consistency_loss(sim_next, pred)
    total = (
        w["data"] * l_data
        + w["phys"] * l_phys
        + w["boundary"] * l_bound
        + w["consistency"] * l_cons
    )
    return {
        "total": total,
        "L_data": l_data,
        "L_phys": l_phys,
        "L_boundary": l_bound,
        "L_consistency": l_cons,
    }
