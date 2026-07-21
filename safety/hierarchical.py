"""Hierarchical 5-level safety architecture for ELIXIR."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config.settings import ACTION_LIMITS, NORMAL_RANGES
from safety.constraints import (
    enforce_limits,
    physiological_guard,
    rate_limit,
    safety_penalty,
)


class SafetyLevel(IntEnum):
    ACTION_VALIDATION = 1
    CLINICAL_CONSTRAINTS = 2
    PHYSIOLOGY_GUARDRAILS = 3
    RISK_PREDICTION = 4
    EMERGENCY_OVERRIDE = 5


@dataclass
class SafetyIntervention:
    level: SafetyLevel
    original_action: int
    modified_action: int
    reason: str
    penalty: float = 0.0


@dataclass
class HierarchicalSafetyController:
    """
    Five-level hierarchical safety architecture.

    Level 1: Action validation (valid discrete range)
    Level 2: Clinical constraints (rate limits, treatment caps)
    Level 3: Physiology guardrails (BP/SpO2/lactate overrides)
    Level 4: Risk prediction (mortality/shock-based modification)
    Level 5: Emergency intervention override (catastrophic states)
    """

    previous_action: Optional[int] = None
    max_rate_delta: int = 2
    collapse_threshold_bp: float = 50.0
    collapse_threshold_spo2: float = 70.0
    warning_bp: float = 70.0
    warning_spo2: float = 85.0
    mortality_override_threshold: float = 0.75
    intervention_log: List[SafetyIntervention] = field(default_factory=list)

    def reset(self) -> None:
        self.previous_action = None
        self.intervention_log.clear()

    def _level1_validate(self, action: int) -> Tuple[int, Optional[SafetyIntervention]]:
        original = int(action)
        validated = enforce_limits(original)
        if validated != original:
            return validated, SafetyIntervention(
                SafetyLevel.ACTION_VALIDATION, original, validated,
                "Action clipped to valid discrete range",
            )
        return validated, None

    def _level2_clinical(self, action: int) -> Tuple[int, Optional[SafetyIntervention]]:
        original = action
        limited = rate_limit(action, self.previous_action, self.max_rate_delta)
        if limited != original:
            return limited, SafetyIntervention(
                SafetyLevel.CLINICAL_CONSTRAINTS, original, limited,
                f"Rate limit exceeded (max delta={self.max_rate_delta})",
                penalty=-2.0,
            )
        return limited, None

    def _level3_physiology(
        self, action: int, state: np.ndarray
    ) -> Tuple[int, Optional[SafetyIntervention]]:
        original = action
        guarded = physiological_guard(action, state)
        if guarded != original:
            bp, spo2, lactate = state[0], state[2], state[3]
            return guarded, SafetyIntervention(
                SafetyLevel.PHYSIOLOGY_GUARDRAILS, original, guarded,
                f"Physiological guard: BP={bp:.1f}, SpO2={spo2:.1f}, Lac={lactate:.1f}",
                penalty=-5.0,
            )
        return guarded, None

    def _level4_risk(
        self, action: int, state: np.ndarray
    ) -> Tuple[int, Optional[SafetyIntervention], float]:
        mortality = float(state[11]) if len(state) > 11 else float(state[-1])
        shock = float(state[10]) if len(state) > 10 else 0.0
        penalty = 0.0
        modified = action

        if mortality > 0.5 and action < 3:
            modified = max(modified, 3)
            penalty -= 8.0
            return modified, SafetyIntervention(
                SafetyLevel.RISK_PREDICTION, action, modified,
                f"High mortality risk ({mortality:.2f}) — escalating treatment",
                penalty=penalty,
            ), penalty

        if shock > 1.5 and action < 2:
            modified = max(modified, 2)
            penalty -= 5.0
            return modified, SafetyIntervention(
                SafetyLevel.RISK_PREDICTION, action, modified,
                f"Elevated shock index ({shock:.2f})",
                penalty=penalty,
            ), penalty

        return modified, None, penalty

    def _level5_emergency(
        self, action: int, state: np.ndarray
    ) -> Tuple[int, Optional[SafetyIntervention], float, bool]:
        bp = float(state[0])
        spo2 = float(state[2])
        mortality = float(state[11]) if len(state) > 11 else float(state[-1])
        catastrophic = False
        penalty = 0.0
        modified = action

        if bp < self.collapse_threshold_bp or spo2 < self.collapse_threshold_spo2:
            modified = 5  # Maximum resuscitation bundle
            catastrophic = True
            penalty -= 150.0
            return modified, SafetyIntervention(
                SafetyLevel.EMERGENCY_OVERRIDE, action, modified,
                f"EMERGENCY: BP={bp:.1f}, SpO2={spo2:.1f} — full resuscitation",
                penalty=penalty,
            ), penalty, catastrophic

        if mortality > self.mortality_override_threshold:
            modified = max(modified, 4)
            penalty -= 50.0
            return modified, SafetyIntervention(
                SafetyLevel.EMERGENCY_OVERRIDE, action, modified,
                f"Critical mortality ({mortality:.2f}) — aggressive override",
                penalty=penalty,
            ), penalty, catastrophic

        return modified, None, penalty, catastrophic

    def enforce_safety(
        self, action: Any, state: Optional[np.ndarray] = None
    ) -> Tuple[int, Dict]:
        """
        Full hierarchical safety pipeline.
        Returns (safe_action, safety_info_dict).
        """
        if isinstance(action, (np.ndarray, list, tuple)):
            action = int(np.asarray(action).item())

        interventions: List[SafetyIntervention] = []
        total_penalty = 0.0
        catastrophic = False

        action, iv = self._level1_validate(action)
        if iv:
            interventions.append(iv)

        if state is None:
            self.previous_action = action
            return action, {"interventions": [], "penalty": 0.0, "catastrophic": False}

        action, iv = self._level2_clinical(action)
        if iv:
            interventions.append(iv)
            total_penalty += iv.penalty

        action, iv = self._level3_physiology(action, state)
        if iv:
            interventions.append(iv)
            total_penalty += iv.penalty

        action, iv, risk_pen = self._level4_risk(action, state)
        if iv:
            interventions.append(iv)
            total_penalty += risk_pen

        action, iv, emerg_pen, catastrophic = self._level5_emergency(action, state)
        if iv:
            interventions.append(iv)
            total_penalty += emerg_pen

        total_penalty += safety_penalty(action, state)

        self.previous_action = action
        self.intervention_log.extend(interventions)

        info = {
            "interventions": [
                {
                    "level": iv.level.name,
                    "original": iv.original_action,
                    "modified": iv.modified_action,
                    "reason": iv.reason,
                    "penalty": iv.penalty,
                }
                for iv in interventions
            ],
            "penalty": total_penalty,
            "catastrophic": catastrophic,
            "safe_action": action,
        }
        return action, info

    def evaluate_risk(self, state: np.ndarray) -> Tuple[float, bool]:
        """Backward-compatible risk evaluation."""
        bp = float(state[0])
        spo2 = float(state[2])
        shock_index = float(state[10]) if len(state) > 10 else float(state[-1])

        risk_penalty = 0.0
        catastrophic = False

        if bp < self.collapse_threshold_bp or spo2 < self.collapse_threshold_spo2:
            risk_penalty -= 150.0
            catastrophic = True

        if bp < self.warning_bp:
            risk_penalty -= 20.0
        if spo2 < self.warning_spo2:
            risk_penalty -= 20.0
        if shock_index > 1.2:
            risk_penalty -= 30.0 * (shock_index ** 2)

        return risk_penalty, catastrophic

    def get_intervention_count(self) -> int:
        return len(self.intervention_log)
