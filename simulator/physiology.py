# ============================================================
# ELIXIR ULTRA DIGITAL TWIN PHYSIOLOGY ENGINE
# simulator/physiology.py
# Backward-compatible facade over coupled PhysiologyEngine
# ============================================================

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from simulator.engine import PhysiologyEngine
from simulator.models.pharmacokinetics import DrugBuffer

# Module-level engine (lazy init for backward compat)
_engine: Optional[PhysiologyEngine] = None


def _get_engine() -> PhysiologyEngine:
    global _engine
    if _engine is None:
        _engine = PhysiologyEngine()
    return _engine


def set_physiology_engine(engine: PhysiologyEngine) -> None:
    """Inject custom engine for reproducibility / scenario control."""
    global _engine
    _engine = engine


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def noise(scale):
    return np.random.normal(0, scale)


# Re-export DrugBuffer for backward compatibility
__all__ = [
    "DrugBuffer",
    "initialize_patient",
    "initialize_buffers",
    "update_patient",
    "sigmoid",
    "noise",
    "set_physiology_engine",
]


def initialize_patient(patient_profile: Optional[Dict] = None):
    engine = _get_engine()
    profile = patient_profile or {"trauma_severity": 0.5}
    return engine.initialize_patient(profile)


def initialize_buffers():
    return _get_engine().initialize_buffers()


def update_patient(state, action, buffers, patient_profile):
    """
    Multi-organ physiological simulation step.
    Delegates to coupled PhysiologyEngine while preserving legacy API.
    """
    engine = _get_engine()
    return engine.step(state, action, buffers, patient_profile)
