# ============================================================
# ELIXIR PATIENT VARIABILITY ENGINE
# simulator/variability.py
# Synthetic ICU Population Generator with configurable phenotypes
# ============================================================

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional

import numpy as np

from config.settings import SEVERITY_LEVELS


class PhenotypePreset(str, Enum):
    YOUNG_HEALTHY = "young_healthy"
    ELDERLY_FRAIL = "elderly_frail"
    CARDIAC_LIMITED = "cardiac_limited"
    BLEEDER = "bleeder"
    RESPIRATORY_COMPROMISED = "respiratory_compromised"
    RENAL_INSUFFICIENT = "renal_insufficient"
    RANDOM = "random"


@dataclass
class PatientVariabilityEngine:
    """Generates physiologically diverse digital twin patients."""

    seed: Optional[int] = None
    severity: Optional[str] = None
    preset: PhenotypePreset = PhenotypePreset.RANDOM
    rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def sample(self) -> Dict:
        if self.preset != PhenotypePreset.RANDOM:
            return self._preset_profile(self.preset)
        return self._random_profile()

    def _trauma_severity(self) -> float:
        if self.severity and self.severity in SEVERITY_LEVELS:
            base = SEVERITY_LEVELS[self.severity]
            return float(np.clip(base + self.rng.normal(0, 0.05), 0.1, 1.0))
        return float(self.rng.uniform(0.3, 1.0))

    def _random_profile(self) -> Dict:
        age = float(self.rng.uniform(18, 85))
        weight = float(self.rng.uniform(55, 110))
        age_factor = float(np.clip(1.0 + (age - 50) / 100, 0.7, 1.5))
        baseline_health = float(self.rng.uniform(0.5, 1.2))

        return {
            "age": age,
            "weight": weight,
            "age_factor": age_factor,
            "baseline_health": baseline_health,
            "vascular_resistance": float(self.rng.uniform(0.8, 1.3)),
            "cardiac_reserve": float(self.rng.uniform(0.6, 1.2)),
            "autonomic_response": float(self.rng.uniform(0.7, 1.4)),
            "bleeding_rate": float(self.rng.uniform(0.7, 1.6)),
            "coagulation_efficiency": float(self.rng.uniform(0.6, 1.3)),
            "fluid_sensitivity": float(self.rng.uniform(0.8, 1.3)),
            "vasopressor_sensitivity": float(self.rng.uniform(0.7, 1.5)),
            "transfusion_efficiency": float(self.rng.uniform(0.8, 1.4)),
            "oxygen_extraction_efficiency": float(self.rng.uniform(0.7, 1.3)),
            "lung_resilience": float(self.rng.uniform(0.6, 1.2)),
            "lung_function": float(self.rng.uniform(0.6, 1.2)),
            "shock_tolerance": float(self.rng.uniform(0.6, 1.4)),
            "lactate_clearance_rate": float(self.rng.uniform(0.7, 1.3)),
            "organ_resilience": float(self.rng.uniform(0.6, 1.4)),
            "inflammatory_tendency": float(self.rng.uniform(0.7, 1.5)),
            "renal_reserve": float(self.rng.uniform(0.5, 1.2)),
            "drug_sensitivity": float(self.rng.uniform(0.7, 1.4)),
            "trauma_severity": self._trauma_severity(),
        }

    def _preset_profile(self, preset: PhenotypePreset) -> Dict:
        base = self._random_profile()
        modifiers = {
            PhenotypePreset.YOUNG_HEALTHY: {
                "age": 28, "age_factor": 0.85, "baseline_health": 1.2,
                "cardiac_reserve": 1.15, "organ_resilience": 1.2,
            },
            PhenotypePreset.ELDERLY_FRAIL: {
                "age": 78, "age_factor": 1.35, "baseline_health": 0.6,
                "cardiac_reserve": 0.7, "renal_reserve": 0.6,
            },
            PhenotypePreset.CARDIAC_LIMITED: {
                "cardiac_reserve": 0.55, "vasopressor_sensitivity": 1.4,
            },
            PhenotypePreset.BLEEDER: {
                "bleeding_rate": 1.5, "coagulation_efficiency": 0.55,
                "trauma_severity": max(base["trauma_severity"], 0.7),
            },
            PhenotypePreset.RESPIRATORY_COMPROMISED: {
                "lung_resilience": 0.55, "lung_function": 0.5,
                "oxygen_extraction_efficiency": 0.65,
            },
            PhenotypePreset.RENAL_INSUFFICIENT: {
                "renal_reserve": 0.45, "fluid_sensitivity": 0.7,
            },
        }
        base.update(modifiers.get(preset, {}))
        return base


def patient_parameters(
    seed: Optional[int] = None,
    severity: Optional[str] = None,
    preset: str = "random",
) -> Dict:
    """
    Generates a physiologically diverse digital twin patient.
    Backward-compatible entry point.
    """
    try:
        phenotype = PhenotypePreset(preset)
    except ValueError:
        phenotype = PhenotypePreset.RANDOM

    engine = PatientVariabilityEngine(seed=seed, severity=severity, preset=phenotype)
    return engine.sample()
