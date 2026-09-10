"""Hemorrhage progression with coagulation and scenario modifiers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class HemorrhageModel:
    """Progressive blood loss with phenotype-dependent bleeding."""

    base_bleed_rate: float = 0.5

    def step(
        self,
        blood_loss: float,
        organ_stress: float,
        effects: Dict[str, float],
        profile: Dict,
        scenario: Dict,
        rng: np.random.Generator,
    ) -> Tuple[float, float]:
        trauma = profile.get("trauma_severity", 0.5)
        bleeding_rate = profile.get("bleeding_rate", 1.0)
        coagulation = profile.get("coagulation_efficiency", 1.0)
        age_factor = profile.get("age_factor", 1.0)

        scenario_mult = scenario.get("bleed_multiplier", 1.0)
        septic = scenario.get("septic_complication", False)

        bleed_rate = (
            self.base_bleed_rate
            * rng.uniform(0.3, 1.0)
            * trauma
            * bleeding_rate
            * scenario_mult
            * age_factor
        )

        # Transfusion slows bleeding via coagulation support
        bleed_reduction = 0.05 * effects["blood_effect"] * coagulation
        bleed_rate = max(0.05, bleed_rate - bleed_reduction)

        if septic:
            bleed_rate *= 0.7  # DIC-like coagulopathy increases effective loss
            organ_stress += 0.01

        blood_loss = blood_loss + bleed_rate * (1.0 + organ_stress * 0.5)
        return float(blood_loss), float(bleed_rate)
