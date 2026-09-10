"""Uncertainty estimation for ELIXIR-PINN (MC dropout)."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from pinn.constraints import action_onehot
from pinn.residual import ACTION_DIM, STATE_DIM

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None


class MCDropoutUncertainty:
    """Monte Carlo dropout for epistemic uncertainty on residual predictions."""

    def __init__(self, model, n_samples: int = 10):
        self.model = model
        self.n_samples = n_samples

    def predict(self, state: np.ndarray, action: int) -> Tuple[np.ndarray, np.ndarray]:
        if torch is None or self.model is None:
            return np.zeros(STATE_DIM, dtype=np.float32), np.zeros(STATE_DIM, dtype=np.float32)

        s = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        a = torch.tensor(action_onehot(action), dtype=torch.float32).unsqueeze(0)

        self.model.train()  # enable dropout
        preds = []
        with torch.no_grad():
            for _ in range(self.n_samples):
                delta = self.model(s, a).squeeze(0).cpu().numpy()
                preds.append(state + delta)
        self.model.eval()
        preds = np.array(preds, dtype=np.float32)
        mean = preds.mean(axis=0)
        var = preds.var(axis=0)
        return mean.astype(np.float32), var.astype(np.float32)


def calibration_metrics(
    predicted_var: np.ndarray,
    errors: np.ndarray,
    n_bins: int = 10,
) -> dict:
    """Simple calibration: correlation between predicted variance and squared error."""
    if len(errors) == 0:
        return {"u_cal": float("nan"), "coverage_95": float("nan")}
    sq_err = errors ** 2
    if np.std(predicted_var) < 1e-9:
        return {"u_cal": 0.0, "coverage_95": float(np.mean(sq_err < np.percentile(sq_err, 95)))}
    corr = float(np.corrcoef(predicted_var.flatten(), sq_err.flatten())[0, 1])
    threshold = np.percentile(predicted_var, 95)
    covered = float(np.mean(sq_err[predicted_var > threshold] > np.median(sq_err)))
    return {"u_cal": corr, "coverage_95": 1.0 - covered}
