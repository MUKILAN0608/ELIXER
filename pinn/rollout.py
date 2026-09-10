"""Multi-step rollout validation for ELIXIR-PINN."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from pinn.constraints import boundary_violation_rate, physics_violation_rate
from pinn.model import ELIXIRPINN


def one_step_metrics(
    pinn: ELIXIRPINN,
    states: np.ndarray,
    actions: np.ndarray,
    next_states: np.ndarray,
) -> Dict[str, float]:
    errors = []
    physics_viol = []
    pinn_preds = []
    for s, a, target in zip(states, actions, next_states):
        pred, _, _ = pinn.predict(s, int(a))
        pinn_preds.append(pred)
        errors.append(float(np.mean((pred - target) ** 2)))
        physics_viol.append(physics_violation_rate(s, pred, int(a)))
    pinn_preds = np.array(pinn_preds)
    return {
        "mae": float(np.mean(np.abs(pinn_preds - next_states))),
        "rmse": float(np.sqrt(np.mean((pinn_preds - next_states) ** 2))),
        "physics_violation_rate": float(np.mean(physics_viol)),
        "boundary_violation_rate": boundary_violation_rate(pinn_preds),
        "n_samples": len(states),
    }


def multi_step_rollout(
    pinn: ELIXIRPINN,
    init_state: np.ndarray,
    actions: List[int],
    ground_truth: List[np.ndarray] | None = None,
) -> Dict[str, float]:
    """Roll out PINN for horizon H; compare to simulator if ground_truth provided."""
    state = np.asarray(init_state, dtype=np.float32)
    preds = [state.copy()]
    for a in actions:
        state, _, _ = pinn.predict(state, int(a))
        preds.append(state.copy())

    metrics: Dict[str, float] = {"horizon": len(actions), "rollout_drift": 0.0}
    if ground_truth:
        drifts = [float(np.mean((p - g) ** 2)) for p, g in zip(preds[1:], ground_truth)]
        metrics["rollout_drift"] = float(np.mean(drifts))
        metrics["final_rmse"] = float(np.sqrt(drifts[-1])) if drifts else 0.0
    metrics["boundary_violation_rate"] = boundary_violation_rate(np.array(preds))
    return metrics
