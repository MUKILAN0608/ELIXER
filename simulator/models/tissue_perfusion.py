"""Tissue perfusion and microcirculatory failure."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class TissuePerfusionModel:
    """Microcirculation and regional perfusion index."""

    micro_decay: float = 0.015

    def step(
        self,
        micro: float,
        bp: float,
        spo2: float,
        shock_index: float,
        vaso_effect: float,
        profile: dict,
    ) -> Tuple[float, float]:
        renal_reserve = profile.get("renal_reserve", 1.0)
        perfusion = (bp / 120.0) * (spo2 / 100.0)

        micro -= self.micro_decay * vaso_effect
        micro -= 0.01 * shock_index
        micro = float(np.clip(micro, 0.0, 1.0))

        tissue_perfusion_index = perfusion * micro * renal_reserve
        return micro, float(tissue_perfusion_index)
