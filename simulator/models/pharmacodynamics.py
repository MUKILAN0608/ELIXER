"""Pharmacodynamic response models with patient-specific sensitivity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass
class PharmacodynamicModel:
    """Maps delayed drug concentrations to physiological effect magnitudes."""

    fluid_sensitivity: float = 1.0
    vasopressor_sensitivity: float = 1.0
    transfusion_efficiency: float = 1.0
    lung_response: float = 1.0

    @classmethod
    def from_profile(cls, profile: Dict) -> "PharmacodynamicModel":
        return cls(
            fluid_sensitivity=profile.get("fluid_sensitivity", 1.0),
            vasopressor_sensitivity=profile.get("vasopressor_sensitivity", 1.0),
            transfusion_efficiency=profile.get("transfusion_efficiency", 1.0),
            lung_response=profile.get("lung_resilience", 1.0),
        )

    def effects(self, delayed: Dict[str, float]) -> Dict[str, float]:
        return {
            "fluid_effect": delayed["fluid"] * self.fluid_sensitivity,
            "vaso_effect": delayed["vaso"] * self.vasopressor_sensitivity,
            "blood_effect": delayed["blood"] * self.transfusion_efficiency,
            "fio2_effect": (delayed["fio2"] - 21.0) * 0.01 * self.lung_response,
        }
