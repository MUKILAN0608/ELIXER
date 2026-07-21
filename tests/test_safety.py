"""Tests for ELIXIR safety architecture."""

import numpy as np
import pytest

from safety.hierarchical import HierarchicalSafetyController, SafetyLevel
from safety.constraints import safe_action, enforce_limits
from safety.risk_controller import RiskController


class TestSafety:
    def test_action_validation(self):
        ctrl = HierarchicalSafetyController()
        action, info = ctrl.enforce_safety(99, None)
        assert action == 5

    def test_physiological_guard(self):
        ctrl = HierarchicalSafetyController()
        state = np.array([55, 120, 80, 5, 2, 12, 30, 0.2, 0.8, 0.9, 2.0, 0.3])
        action, info = ctrl.enforce_safety(0, state)
        assert action >= 2
        assert len(info["interventions"]) > 0

    def test_emergency_override(self):
        ctrl = HierarchicalSafetyController()
        state = np.array([45, 140, 65, 8, 5, 8, 10, 0.5, 0.3, 0.4, 3.0, 0.8])
        action, info = ctrl.enforce_safety(0, state)
        assert action == 5
        assert info["catastrophic"] is True

    def test_backward_compat_risk_controller(self):
        rc = RiskController()
        state = np.array([80, 100, 90, 3, 1, 14, 40, 0.1, 0.9, 0.9, 1.2, 0.1])
        action = rc.enforce_safety(1, state)
        assert 0 <= action <= 5

    def test_rate_limiting(self):
        prev = 0
        limited = safe_action(5, np.array([80, 100, 90, 3, 1, 14, 40, 0.1, 0.9, 0.9, 1.2, 0.1]), prev)
        assert limited <= 2
