"""Oxygen delivery, extraction, and SpO2 dynamics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


@dataclass
class OxygenTransportModel:
    """Coupled DO2, hemoglobin, and pulmonary oxygenation."""

    def step(
        self,
        spo2: float,
        cardiac_output: float,
        blood_loss: float,
        organ_stress: float,
        effects: Dict[str, float],
        profile: Dict,
        rng: np.random.Generator,
    ) -> Tuple[float, float, float, float]:
        hemoglobin = 8.0 + 1.5 * effects["blood_effect"]
        hemoglobin = max(4.0, hemoglobin - 0.02 * blood_loss)

        o2_extraction = profile.get("oxygen_extraction_efficiency", 1.0)
        lung_resilience = profile.get("lung_resilience", 1.0)

        oxygen_delivery = (
            cardiac_output * hemoglobin * (spo2 / 100.0) * o2_extraction
        )
        hypoxia = _sigmoid(8.0 - oxygen_delivery)

        spo2_delta = (
            0.15 * effects["fio2_effect"] * 100
            - 0.35 * blood_loss
            - 3.0 * organ_stress / lung_resilience
            + float(rng.normal(0, 0.4))
        )
        spo2 = float(np.clip(spo2 + spo2_delta, 60, 100))

        return spo2, oxygen_delivery, hypoxia, hemoglobin
