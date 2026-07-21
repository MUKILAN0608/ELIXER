"""Coupled physiology engine orchestrating all subsystem models."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from config.settings import PHYSIOLOGY, PHARMACO_DELAY, NOISE, MORTALITY
from simulator.models.cardiovascular import CardiovascularModel
from simulator.models.hemorrhage import HemorrhageModel
from simulator.models.lactate_metabolism import LactateMetabolismModel
from simulator.models.organ_failure import OrganFailureModel
from simulator.models.oxygen_transport import OxygenTransportModel
from simulator.models.pharmacodynamics import PharmacodynamicModel
from simulator.models.pharmacokinetics import PharmacokineticModel, DrugBuffer
from simulator.models.tissue_perfusion import TissuePerfusionModel
from simulator.scenarios import ScenarioSampler


class PhysiologyEngine:
    """Research-grade coupled multi-organ physiology simulator."""

    def __init__(
        self,
        rng: Optional[np.random.Generator] = None,
        scenario: Optional[str] = None,
        seed: Optional[int] = None,
    ):
        self._seed = seed
        if rng is not None:
            self.rng = rng
        elif seed is not None:
            self.rng = np.random.default_rng(seed)
        else:
            self.rng = np.random.default_rng()
        self.scenario_sampler = ScenarioSampler(scenario=scenario, seed=seed)

        self.pk = PharmacokineticModel.from_config(PHARMACO_DELAY)
        self.cv = CardiovascularModel.from_config(PHYSIOLOGY)
        self.hemorrhage = HemorrhageModel()
        self.oxygen = OxygenTransportModel()
        self.perfusion = TissuePerfusionModel(
            micro_decay=PHYSIOLOGY.get("microcirculation_decay", 0.015)
        )
        self.lactate_model = LactateMetabolismModel.from_config(PHYSIOLOGY)
        self.organ = OrganFailureModel.from_config(PHYSIOLOGY)

    def initialize_patient(
        self,
        profile: Dict,
        scenario: Optional[Dict] = None,
    ) -> Dict:
        scenario = scenario or self.scenario_sampler.sample()
        bp_lo, bp_hi = scenario.get("bp_range", (80, 100))
        lac_lo, lac_hi = scenario.get("lactate_range", (3, 6))

        return {
            "bp": float(self.rng.uniform(bp_lo, bp_hi)),
            "hr": float(self.rng.uniform(90, 120)),
            "spo2": float(self.rng.uniform(88, 96)),
            "lactate": float(self.rng.uniform(lac_lo, lac_hi)),
            "gcs": float(self.rng.uniform(10, 15)),
            "urine_output": 40.0,
            "blood_loss": 1.0,
            "organ_stress": scenario.get("organ_stress_init", 0.2),
            "reserve": 1.0,
            "microcirculation": 1.0,
            "mortality_risk": 0.0,
            "hemoglobin": 12.0,
            "oxygen_delivery": 8.0,
            "tissue_perfusion": 0.8,
            "shock_index": 0.0,
            "bleed_rate": 0.0,
            "_scenario": scenario,
        }

    def initialize_buffers(self) -> Dict[str, DrugBuffer]:
        return self.pk.buffers

    def step(
        self,
        state: Dict,
        action: Dict,
        buffers: Dict,
        profile: Dict,
    ) -> Dict:
        scenario = state.get("_scenario", self.scenario_sampler.sample())
        pd = PharmacodynamicModel.from_profile(profile)

        # Legacy buffer compatibility
        if "fluid" in buffers and hasattr(buffers["fluid"], "push"):
            delayed = {
                "fluid": buffers["fluid"].push(action.get("fluid", 0)),
                "vaso": buffers["vaso"].push(action.get("vaso", 0.0)),
                "blood": buffers["blood"].push(action.get("transfusion", 0)),
                "fio2": float(action.get("fio2", 21.0)),
            }
        else:
            delayed = self.pk.apply(action)

        effects = pd.effects(delayed)

        blood_loss, bleed_rate = self.hemorrhage.step(
            state["blood_loss"],
            state["organ_stress"],
            effects,
            profile,
            scenario,
            self.rng,
        )

        bp, hr, cardiac_output = self.cv.step(
            state["bp"],
            state["hr"],
            blood_loss,
            state["organ_stress"],
            effects,
            profile,
            self.rng,
        )

        spo2, do2, hypoxia, hb = self.oxygen.step(
            state["spo2"],
            cardiac_output,
            blood_loss,
            state["organ_stress"],
            effects,
            profile,
            self.rng,
        )

        micro, tissue_perf = self.perfusion.step(
            state["microcirculation"],
            bp,
            spo2,
            state.get("shock_index", 0.0),
            effects["vaso_effect"],
            profile,
        )

        lactate, shock_index = self.lactate_model.step(
            state["lactate"],
            bp,
            hypoxia,
            tissue_perf,
            effects,
            profile,
            self.rng,
        )

        organ_out = self.organ.step(
            state["organ_stress"],
            state["reserve"],
            state["gcs"],
            state["urine_output"],
            bp,
            lactate,
            hypoxia,
            shock_index,
            effects,
            profile,
        )

        state.update({
            "bp": bp,
            "hr": hr,
            "spo2": spo2,
            "lactate": lactate,
            "blood_loss": blood_loss,
            "microcirculation": micro,
            "shock_index": shock_index,
            "hemoglobin": hb,
            "oxygen_delivery": do2,
            "tissue_perfusion": tissue_perf,
            "bleed_rate": bleed_rate,
            **organ_out,
            "_scenario": scenario,
        })

        return state
