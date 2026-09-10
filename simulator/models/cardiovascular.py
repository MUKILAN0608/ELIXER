"""Cardiovascular dynamics with coupled BP, HR, and cardiac output."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


def _noise(scale: float, rng: np.random.Generator) -> float:
    return float(rng.normal(0, scale))


@dataclass
class CardiovascularModel:
    """Guyton-inspired simplified cardiovascular loop."""

    fluid_bp_gain: float = 0.02
    vaso_bp_gain: float = 22.0
    blood_bp_gain: float = 14.0
    organ_stress_impact: float = 5.0

    def step(
        self,
        bp: float,
        hr: float,
        blood_loss: float,
        organ_stress: float,
        effects: Dict[str, float],
        profile: Dict,
        rng: np.random.Generator,
    ) -> Tuple[float, float, float]:
        vascular_resistance = profile.get("vascular_resistance", 1.0)
        cardiac_reserve = profile.get("cardiac_reserve", 1.0)
        autonomic = profile.get("autonomic_response", 1.0)

        fluid = effects["fluid_effect"]
        vaso = effects["vaso_effect"]
        blood = effects["blood_effect"]

        # Mean arterial pressure dynamics
        bp_delta = (
            self.fluid_bp_gain * fluid
            + self.vaso_bp_gain * vaso / vascular_resistance
            + self.blood_bp_gain * blood
            - 0.9 * blood_loss
            - self.organ_stress_impact * organ_stress
            + _noise(1.5, rng)
        )
        bp = bp + bp_delta

        # Heart rate compensatory response
        hr_delta = (
            0.6 * blood_loss * autonomic
            - 0.2 * fluid
            - 0.15 * vaso * 10
            + _noise(1.0, rng)
        )
        hr = hr + hr_delta

        # Cardiac output (L/min approximation)
        cardiac_output = (hr * bp * cardiac_reserve) / 1000.0

        bp = float(np.clip(bp, 35, 170))
        hr = float(np.clip(hr, 30, 200))

        return bp, hr, cardiac_output

    @classmethod
    def from_config(cls, config: Dict) -> "CardiovascularModel":
        return cls(
            fluid_bp_gain=config.get("fluid_bp_gain", 0.02),
            vaso_bp_gain=config.get("vaso_bp_gain", 22.0),
            blood_bp_gain=config.get("blood_bp_gain", 14.0),
            organ_stress_impact=config.get("organ_stress_impact", 5.0),
        )
