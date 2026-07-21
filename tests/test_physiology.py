"""Tests for ELIXIR physiology engine."""

import numpy as np
import pytest

from simulator.engine import PhysiologyEngine
from simulator.variability import patient_parameters, PhenotypePreset, PatientVariabilityEngine
from simulator.scenarios import ScenarioSampler, TraumaScenario


class TestPhysiologyEngine:
    def test_initialize_patient(self):
        engine = PhysiologyEngine(seed=42)
        profile = patient_parameters(seed=42)
        state = engine.initialize_patient(profile)
        assert 35 <= state["bp"] <= 170
        assert 60 <= state["spo2"] <= 100
        assert state["reserve"] == 1.0

    def test_step_updates_state(self):
        engine = PhysiologyEngine(seed=42)
        profile = patient_parameters(seed=42)
        state = engine.initialize_patient(profile)
        buffers = engine.initialize_buffers()
        action = {"fluid": 500, "vaso": 0.0, "transfusion": 0, "fio2": 30}

        new_state = engine.step(state, action, buffers, profile)
        assert new_state is state
        assert "mortality_risk" in new_state
        assert new_state["mortality_risk"] >= 0

    def test_phenotype_affects_trajectory(self):
        engine1 = PhysiologyEngine(seed=42)
        engine2 = PhysiologyEngine(seed=42)

        profile_bleeder = PatientVariabilityEngine(seed=42, preset=PhenotypePreset.BLEEDER).sample()
        profile_healthy = PatientVariabilityEngine(seed=42, preset=PhenotypePreset.YOUNG_HEALTHY).sample()

        s1 = engine1.initialize_patient(profile_bleeder)
        s2 = engine2.initialize_patient(profile_healthy)
        b1 = engine1.initialize_buffers()
        b2 = engine2.initialize_buffers()
        action = {"fluid": 0, "vaso": 0.0, "transfusion": 0, "fio2": 21}

        for _ in range(10):
            s1 = engine1.step(s1, action, b1, profile_bleeder)
            s2 = engine2.step(s2, action, b2, profile_healthy)

        assert s1["blood_loss"] != s2["blood_loss"] or s1["bp"] != s2["bp"]

    def test_all_scenarios_sample(self):
        sampler = ScenarioSampler(seed=42)
        for scenario in TraumaScenario:
            sampler.scenario = scenario.value
            cfg = sampler.sample()
            assert "bleed_multiplier" in cfg


class TestVariability:
    def test_patient_parameters_backward_compat(self):
        params = patient_parameters(seed=123)
        assert "age" in params
        assert "trauma_severity" in params
        assert "renal_reserve" in params

    def test_presets(self):
        for preset in PhenotypePreset:
            if preset == PhenotypePreset.RANDOM:
                continue
            params = patient_parameters(seed=42, preset=preset.value)
            assert params["age"] > 0
