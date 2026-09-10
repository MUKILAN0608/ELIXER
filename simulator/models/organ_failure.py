"""Multi-organ failure cascade and reserve depletion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


@dataclass
class OrganFailureModel:
    """Organ stress, reserve, GCS, urine output, and mortality risk."""

    reserve_decay: float = 0.004

    def step(
        self,
        organ_stress: float,
        reserve: float,
        gcs: float,
        urine: float,
        bp: float,
        lactate: float,
        hypoxia: float,
        shock_index: float,
        effects: dict,
        profile: dict,
    ) -> Dict[str, float]:
        organ_resilience = profile.get("organ_resilience", 1.0)
        inflammatory = profile.get("inflammatory_tendency", 1.0)
        renal_reserve = profile.get("renal_reserve", 1.0)

        organ_stress += (
            0.03 * shock_index * inflammatory
            + 0.02 * hypoxia
            - 0.015 * effects["blood_effect"]
        ) / organ_resilience
        organ_stress = max(0.0, organ_stress)

        reserve -= self.reserve_decay * shock_index
        reserve -= 0.002 * organ_stress
        reserve = float(np.clip(reserve, 0.0, 1.0))

        perfusion = (bp / 120.0)
        gcs_delta = 2.0 * (perfusion - 0.7) - 0.1 * organ_stress
        gcs = float(np.clip(gcs + gcs_delta, 3.0, 15.0))

        urine_delta = (
            5.0 * (bp / 100.0 - 0.8) * renal_reserve
            - 0.5 * lactate
        )
        urine = float(np.clip(urine + urine_delta, 0.0, 200.0))

        mortality_risk = _sigmoid(
            0.05 * lactate
            + 0.04 * (100.0 - bp)
            + 3.0 * organ_stress
            + 2.0 * (1.0 - reserve)
        )

        return {
            "organ_stress": organ_stress,
            "reserve": reserve,
            "gcs": gcs,
            "urine_output": urine,
            "mortality_risk": mortality_risk,
        }

    @classmethod
    def from_config(cls, config: dict) -> "OrganFailureModel":
        return cls(reserve_decay=config.get("reserve_decay", 0.004))
