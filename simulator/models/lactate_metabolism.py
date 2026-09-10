"""Lactate metabolism and metabolic shock dynamics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


@dataclass
class LactateMetabolismModel:
    """Lactate production/clearance coupled to perfusion and hypoxia."""

    lactate_increase: float = 0.1
    lactate_recovery: float = 0.02

    def step(
        self,
        lactate: float,
        bp: float,
        hypoxia: float,
        tissue_perfusion: float,
        effects: dict,
        profile: dict,
        rng,
    ) -> Tuple[float, float]:
        shock_tolerance = profile.get("shock_tolerance", 1.0)
        clearance_rate = profile.get("lactate_clearance_rate", 1.0)

        shock_index = _sigmoid((90.0 - bp) / 12.0)

        lactate_delta = (
            self.lactate_increase * shock_index / shock_tolerance
            + 0.05 * hypoxia
            - self.lactate_recovery * effects["fluid_effect"] * 0.01
            - 0.03 * effects["blood_effect"]
            - 0.015 * tissue_perfusion * clearance_rate
            + float(rng.normal(0, 0.02))
        )
        lactate = float(np.clip(lactate + lactate_delta, 0.5, 20.0))

        return lactate, shock_index

    @classmethod
    def from_config(cls, config: dict) -> "LactateMetabolismModel":
        return cls(
            lactate_increase=config.get("lactate_increase", 0.1),
            lactate_recovery=config.get("lactate_recovery", 0.02),
        )
