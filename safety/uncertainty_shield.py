"""Uncertainty-aware safety wrapper for ELIXIR-PINN."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from pinn.model import ELIXIRPINN


@dataclass
class UncertaintyShield:
    """
    Risk(a) = predicted_physiological_risk + λ_u * uncertainty(a).
    Rejects or replaces actions above threshold (validation-tuned, not test-tuned).
    """

    pinn: ELIXIRPINN
    uncertainty_threshold: float = 0.35
    lambda_u: float = 1.0
    high_risk_threshold: float = 0.7
    overrides: int = 0
    total: int = 0

    def risk_score(self, state: np.ndarray, action: int) -> float:
        next_s, _, u = self.pinn.predict(state, int(action))
        phys_risk = float(next_s[11]) if len(next_s) > 11 else 0.0
        return phys_risk + self.lambda_u * u

    def filter_action(self, state: np.ndarray, proposed: int) -> int:
        self.total += 1
        score = self.risk_score(state, proposed)
        if score <= self.high_risk_threshold:
            return int(proposed)
        # Try conservative fallback
        for fallback in [0, 1, 2]:
            if self.risk_score(state, fallback) <= self.high_risk_threshold:
                self.overrides += 1
                return fallback
        self.overrides += 1
        return 0

    def metrics(self) -> Dict[str, float]:
        return {
            "uncertainty_overrides": self.overrides,
            "total_actions": self.total,
            "override_rate": self.overrides / max(self.total, 1),
        }


class UncertaintyShieldedPolicy:
    def __init__(self, base_policy: Any, shield: UncertaintyShield):
        self.base = base_policy
        self.shield = shield

    def predict(self, state, deterministic=True):
        proposed, _ = self.base.predict(state, deterministic=deterministic)
        clinical = state[-12:] if len(state) > 12 else state
        safe = self.shield.filter_action(clinical, int(proposed))
        return safe, None

    def reset(self):
        if hasattr(self.base, "reset"):
            self.base.reset()
