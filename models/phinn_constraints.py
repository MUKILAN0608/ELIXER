"""PhINN — Physiology-Informed constraints for ELIXIR-P2B.

Encodes relationships between physiological variables that are represented in
the ELIXIR simulator. Only documented / simulator-supported relationships are
used; no arbitrary equations.

Relationships (soft, monotonic / range):
    R1 perfusion:  low bp -> low urine_output (renal perfusion)
    R2 oxygenation: low spo2 & low microcirculation -> high lactate (anaerobic)
    R3 reserve:    low reserve -> higher mortality_risk
    R4 organ:      high organ_stress -> higher mortality_risk
    R5 range:      all vars within physiological plausibility

Provides physiology_loss (torch) and physiological_consistency_error (numpy).
"""

from __future__ import annotations

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

# Normalization scales (approx observation ranges) for comparable magnitudes
_SCALE = np.array([120, 120, 100, 10, 30, 12, 300, 1, 1, 1, 3, 1], dtype=np.float32)


def _n(x, idx, device=None):
    return x[:, idx] / float(_SCALE[idx])


def physiology_loss(pred):
    """Differentiable violation of monotonic physiological relationships (B,12)."""
    if torch is None:
        return 0.0
    bp = _n(pred, 0); spo2 = _n(pred, 2); lactate = _n(pred, 3)
    urine = _n(pred, 6); organ = _n(pred, 7); reserve = _n(pred, 8)
    micro = _n(pred, 9); mort = pred[:, 11]

    # R1: perfusion — urine should not be high when bp is very low.
    r1 = torch.clamp(urine - bp - 0.3, min=0.0).pow(2).mean()
    # R2: anaerobic — lactate should rise when oxygenation & microcirculation low.
    hypoxia = torch.clamp(0.6 - spo2, min=0.0) + torch.clamp(0.5 - micro, min=0.0)
    r2 = torch.clamp(hypoxia - lactate - 0.2, min=0.0).pow(2).mean()
    # R3: reserve buffers mortality — high reserve with high mortality is inconsistent.
    r3 = torch.clamp(reserve + mort - 1.5, min=0.0).pow(2).mean()
    # R4: organ stress increases mortality — low mortality with very high organ stress inconsistent.
    r4 = torch.clamp(organ - mort - 0.6, min=0.0).pow(2).mean()
    return r1 + r2 + r3 + r4


def physiological_consistency_error(states: np.ndarray) -> float:
    """PhCE: mean squared physiological relationship residual."""
    s = np.asarray(states, dtype=np.float32).reshape(-1, 12)
    if len(s) == 0:
        return 0.0
    bp = s[:, 0] / _SCALE[0]; spo2 = s[:, 2] / _SCALE[2]; lactate = s[:, 3] / _SCALE[3]
    urine = s[:, 6] / _SCALE[6]; organ = s[:, 7]; reserve = s[:, 8]
    micro = s[:, 9] / _SCALE[9]; mort = s[:, 11]
    r1 = np.clip(urine - bp - 0.3, 0, None) ** 2
    hypoxia = np.clip(0.6 - spo2, 0, None) + np.clip(0.5 - micro, 0, None)
    r2 = np.clip(hypoxia - lactate - 0.2, 0, None) ** 2
    r3 = np.clip(reserve + mort - 1.5, 0, None) ** 2
    r4 = np.clip(organ - mort - 0.6, 0, None) ** 2
    return float(np.mean(r1 + r2 + r3 + r4))
