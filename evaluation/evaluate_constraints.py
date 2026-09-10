"""Scientific-constraint evaluation for ELIXIR-P2B (spec §13, §14).

Reports PCE / PhCE / BCE separately and the Scientific Constraint Disagreement
(SCD) diagnostic, plus the correlation between SCD and prediction error.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from models import pinn_constraints, phinn_constraints, binn_constraints
from models.scientific_dynamics import scientific_constraint_disagreement


def consistency_errors(pred_states: np.ndarray) -> Dict[str, float]:
    return {
        "PCE": pinn_constraints.physics_consistency_error(pred_states),
        "PhCE": phinn_constraints.physiological_consistency_error(pred_states),
        "BCE": binn_constraints.biological_consistency_error(pred_states),
    }


def scd_vs_error_correlation(per_sample_pred: np.ndarray, per_sample_target: np.ndarray) -> Dict[str, float]:
    """Compute per-sample SCD and its correlation with per-sample prediction error."""
    scds, errs = [], []
    for p, t in zip(per_sample_pred, per_sample_target):
        p1 = p.reshape(1, -1)
        pce = pinn_constraints.physics_consistency_error(p1)
        phce = phinn_constraints.physiological_consistency_error(p1)
        bce = binn_constraints.biological_consistency_error(p1)
        scds.append(scientific_constraint_disagreement(pce, phce, bce))
        errs.append(float(np.sqrt(np.mean((p - t) ** 2))))
    scds = np.array(scds); errs = np.array(errs)
    if np.std(scds) < 1e-9 or np.std(errs) < 1e-9:
        corr = 0.0
    else:
        corr = float(np.corrcoef(scds, errs)[0, 1])
    return {"scd_error_correlation": corr, "mean_scd": float(np.mean(scds)), "mean_error": float(np.mean(errs))}
