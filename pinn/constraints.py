"""Physiological boundary constraints for ELIXIR-PINN."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

# 12-dim state order (TraumaDigitalTwin.get_state):
# bp, hr, spo2, lactate, blood_loss, gcs, urine, organ_stress,
# reserve, microcirculation, shock_index, mortality_risk
STATE_NAMES = (
    "bp", "hr", "spo2", "lactate", "blood_loss", "gcs",
    "urine_output", "organ_stress", "reserve", "microcirculation",
    "shock_index", "mortality_risk",
)


@dataclass(frozen=True)
class PhysiologicalBounds:
    """Bounds aligned with env/trauma_env.py observation_space."""

    low: np.ndarray
    high: np.ndarray

    @classmethod
    def default(cls) -> "PhysiologicalBounds":
        return cls(
            low=np.array([0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0], dtype=np.float32),
            high=np.array([200, 220, 100, 20, 50, 15, 500, 1, 1, 1, 5, 1], dtype=np.float32),
        )

    def clip(self, state: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(state, dtype=np.float32), self.low, self.high)

    def violation_mask(self, state: np.ndarray) -> np.ndarray:
        s = np.asarray(state, dtype=np.float32)
        return (s < self.low) | (s > self.high)

    def boundary_penalty(self, state: np.ndarray) -> float:
        s = np.asarray(state, dtype=np.float32)
        below = np.maximum(self.low - s, 0.0)
        above = np.maximum(s - self.high, 0.0)
        return float(np.sum(below ** 2 + above ** 2))


def boundary_violation_rate(states: np.ndarray, bounds: PhysiologicalBounds | None = None) -> float:
    bounds = bounds or PhysiologicalBounds.default()
    if len(states) == 0:
        return 0.0
    violations = np.array([bounds.violation_mask(s).any() for s in states])
    return float(violations.mean())


def physics_violation_rate(
    prev_state: np.ndarray,
    next_state: np.ndarray,
    action: int,
    bounds: PhysiologicalBounds | None = None,
) -> float:
    """Rate of transitions violating monotonicity / positivity constraints."""
    bounds = bounds or PhysiologicalBounds.default()
    s0 = np.asarray(prev_state, dtype=np.float32)
    s1 = np.asarray(next_state, dtype=np.float32)
    violations = 0
    checks = 0
    # Positivity: lactate, blood_loss non-negative (already in bounds)
    if s1[3] < 0 or s1[4] < 0:
        violations += 1
    checks += 1
    # SpO2 cannot exceed 100
    if s1[2] > 100.0 + 1e-3:
        violations += 1
    checks += 1
    # Mortality risk in [0, 1]
    if s1[11] < 0 or s1[11] > 1.0 + 1e-3:
        violations += 1
    checks += 1
    # Boundary on next state
    if bounds.violation_mask(s1).any():
        violations += 1
    checks += 1
    return violations / max(checks, 1)


def action_onehot(action: int, action_dim: int = 6) -> np.ndarray:
    oh = np.zeros(action_dim, dtype=np.float32)
    oh[int(action)] = 1.0
    return oh
