"""Trauma scenario definitions for clinical realism."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional

import numpy as np


class TraumaScenario(str, Enum):
    MILD = "mild_trauma"
    MODERATE = "moderate_trauma"
    SEVERE = "severe_trauma"
    MASSIVE_HEMORRHAGE = "massive_hemorrhage"
    SEPTIC = "septic_complications"
    POLYTRAUMA = "polytrauma"


SCENARIO_CONFIG: Dict[str, Dict] = {
    TraumaScenario.MILD.value: {
        "trauma_severity_range": (0.15, 0.35),
        "bleed_multiplier": 0.5,
        "septic_complication": False,
        "organ_stress_init": 0.1,
        "bp_range": (95, 110),
        "lactate_range": (1.5, 3.0),
    },
    TraumaScenario.MODERATE.value: {
        "trauma_severity_range": (0.35, 0.55),
        "bleed_multiplier": 0.8,
        "septic_complication": False,
        "organ_stress_init": 0.15,
        "bp_range": (85, 100),
        "lactate_range": (2.5, 5.0),
    },
    TraumaScenario.SEVERE.value: {
        "trauma_severity_range": (0.55, 0.75),
        "bleed_multiplier": 1.2,
        "septic_complication": False,
        "organ_stress_init": 0.25,
        "bp_range": (75, 95),
        "lactate_range": (4.0, 7.0),
    },
    TraumaScenario.MASSIVE_HEMORRHAGE.value: {
        "trauma_severity_range": (0.75, 1.0),
        "bleed_multiplier": 2.0,
        "septic_complication": False,
        "organ_stress_init": 0.35,
        "bp_range": (60, 85),
        "lactate_range": (5.0, 9.0),
    },
    TraumaScenario.SEPTIC.value: {
        "trauma_severity_range": (0.5, 0.8),
        "bleed_multiplier": 0.9,
        "septic_complication": True,
        "organ_stress_init": 0.3,
        "bp_range": (70, 90),
        "lactate_range": (4.0, 8.0),
    },
    TraumaScenario.POLYTRAUMA.value: {
        "trauma_severity_range": (0.65, 0.95),
        "bleed_multiplier": 1.5,
        "septic_complication": False,
        "organ_stress_init": 0.3,
        "bp_range": (65, 90),
        "lactate_range": (4.5, 8.5),
        "multi_injury": True,
    },
}


@dataclass
class ScenarioSampler:
    """Sample or fix trauma scenarios for reproducible experiments."""

    scenario: Optional[str] = None
    seed: Optional[int] = None
    rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def sample(self) -> Dict:
        if self.scenario and self.scenario in SCENARIO_CONFIG:
            key = self.scenario
        else:
            key = self.rng.choice(list(SCENARIO_CONFIG.keys()))
        return {"name": key, **SCENARIO_CONFIG[key]}

    @staticmethod
    def list_scenarios() -> list:
        return list(SCENARIO_CONFIG.keys())
