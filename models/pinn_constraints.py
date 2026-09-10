"""PINN — Physics-Informed constraints for ELIXIR-P2B.

Constraint-based physics residuals (no invented PDEs), consistent with the
existing pinn/ package. Operates on predicted state trajectories.

Physics constraints (justified by simulator bounds & conservation):
    - physiological box bounds (env observation_space)
    - positivity (lactate, blood_loss, spo2>=0, spo2<=100)
    - bounded per-step change (hemodynamic inertia)
    - shock_index consistency: shock_index ~= hr / max(bp,1)  (definitional)

Provides:
    physics_loss(pred, prev)  -> differentiable torch scalar
    physics_consistency_error(states) -> numpy PCE
    physics_violation_rate(states) -> numpy rate
"""

from __future__ import annotations

from typing import Optional

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

# 12-dim bounds aligned with env observation_space
LOW = np.array([0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0], dtype=np.float32)
HIGH = np.array([200, 220, 100, 20, 50, 15, 500, 1, 1, 1, 5, 1], dtype=np.float32)
MAX_STEP_DELTA = np.array([80, 80, 30, 5, 10, 5, 200, 0.5, 0.5, 0.5, 2, 0.5], dtype=np.float32)


def physics_loss(pred, prev=None, weight_shock: float = 1.0):
    """Differentiable physics penalty on a batch of predicted states (B, 12)."""
    if torch is None:
        return 0.0
    low = torch.tensor(LOW, device=pred.device)
    high = torch.tensor(HIGH, device=pred.device)
    below = torch.clamp(low - pred, min=0.0)
    above = torch.clamp(pred - high, min=0.0)
    l_bound = (below ** 2 + above ** 2).mean()

    # shock_index definitional consistency: si == hr / max(bp,1)
    hr, bp, si = pred[:, 1], pred[:, 0], pred[:, 10]
    si_expected = hr / torch.clamp(bp, min=1.0)
    l_shock = ((si - si_expected) ** 2).mean()

    l_step = 0.0
    if prev is not None:
        max_delta = torch.tensor(MAX_STEP_DELTA, device=pred.device)
        delta = torch.abs(pred - prev)
        l_step = torch.clamp(delta - max_delta, min=0.0).pow(2).mean()

    return l_bound + weight_shock * l_shock + l_step


def physics_violation_rate(states: np.ndarray) -> float:
    s = np.asarray(states, dtype=np.float32).reshape(-1, 12)
    if len(s) == 0:
        return 0.0
    viol = (s < LOW) | (s > HIGH)
    # spo2 <= 100, mortality in [0,1]
    extra = (s[:, 2] > 100.0 + 1e-3) | (s[:, 11] < 0) | (s[:, 11] > 1.0 + 1e-3)
    row_viol = viol.any(axis=1) | extra
    return float(row_viol.mean())


def physics_consistency_error(states: np.ndarray) -> float:
    """PCE: mean squared shock_index definitional residual + boundary excess."""
    s = np.asarray(states, dtype=np.float32).reshape(-1, 12)
    if len(s) == 0:
        return 0.0
    si_expected = s[:, 1] / np.clip(s[:, 0], 1.0, None)
    shock_res = np.mean((s[:, 10] - si_expected) ** 2)
    below = np.clip(LOW - s, 0, None)
    above = np.clip(s - HIGH, 0, None)
    bound_res = np.mean(below ** 2 + above ** 2)
    return float(shock_res + bound_res)
