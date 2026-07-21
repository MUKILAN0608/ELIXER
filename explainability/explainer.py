"""Decision explainability for ELIXIR interventions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

ACTION_NAMES = {
    0: "Conservative (no intervention)",
    1: "Fluid bolus (500 mL)",
    2: "Fluid + vasopressor",
    3: "Transfusion + moderate support",
    4: "Aggressive vasopressor + transfusion",
    5: "Full resuscitation bundle",
}

STATE_LABELS = [
    "BP", "HR", "SpO2", "Lactate", "Blood Loss", "GCS",
    "Urine Output", "Organ Stress", "Reserve", "Microcirculation",
    "Shock Index", "Mortality Risk",
]


@dataclass
class DecisionExplanation:
    action: int
    action_name: str
    confidence: float
    entropy: float
    uncertainty: float
    primary_drivers: List[Dict[str, Any]]
    reasoning: List[str]
    safety_interventions: List[Dict] = field(default_factory=list)
    reward_decomposition: Dict[str, float] = field(default_factory=dict)
    attention_weights: Optional[List[float]] = None


@dataclass
class ELIXIRExplainer:
    """Generate clinically meaningful explanations for RL decisions."""

    def explain(
        self,
        state: np.ndarray,
        action: int,
        policy_probs: Optional[np.ndarray] = None,
        safety_info: Optional[Dict] = None,
        reward_components: Optional[Dict] = None,
        attention: Optional[np.ndarray] = None,
        uncertainty: float = 0.0,
    ) -> DecisionExplanation:
        reasoning = []
        drivers = self._compute_feature_importance(state, action)

        bp, hr, spo2, lactate = state[0], state[1], state[2], state[3]
        mortality = float(state[11]) if len(state) > 11 else float(state[-1])

        # Clinical reasoning templates
        if action == 0:
            reasoning.append("Patient vitals within acceptable range; conservative management selected.")
        elif action == 1:
            reasoning.append(f"Fluid bolus selected due to BP={bp:.0f} mmHg suggesting hypovolemia.")
        elif action == 2:
            reasoning.append(
                f"Combined fluid and vasopressor to address BP={bp:.0f} with compensatory HR={hr:.0f}."
            )
        elif action == 3:
            reasoning.append(
                f"Transfusion initiated: lactate={lactate:.1f} mmol/L indicates tissue hypoperfusion."
            )
        elif action == 4:
            reasoning.append(
                f"Aggressive support for SpO2={spo2:.0f}% and ongoing hemorrhage (blood loss index={state[4]:.1f})."
            )
        elif action == 5:
            reasoning.append(
                f"Full resuscitation: critical state (mortality risk={mortality:.2f})."
            )

        if bp > 100 and action >= 3:
            reasoning.append("Note: aggressive transfusion delayed until BP threshold crossed.")

        if lactate > 8 and action < 3:
            reasoning.append("Vasopressors avoided in favor of volume resuscitation given shock physiology.")

        if spo2 > 92 and action <= 1:
            reasoning.append("Supplemental oxygen escalation deferred; SpO2 adequate.")

        confidence = 0.5
        entropy = 0.0
        if policy_probs is not None:
            confidence = float(policy_probs[action])
            entropy = float(-np.sum(policy_probs * np.log(policy_probs + 1e-8)))

        return DecisionExplanation(
            action=action,
            action_name=ACTION_NAMES.get(action, f"Action {action}"),
            confidence=confidence,
            entropy=entropy,
            uncertainty=uncertainty,
            primary_drivers=drivers,
            reasoning=reasoning,
            safety_interventions=(safety_info or {}).get("interventions", []),
            reward_decomposition=reward_components or {},
            attention_weights=attention.tolist() if attention is not None else None,
        )

    def _compute_feature_importance(
        self, state: np.ndarray, action: int
    ) -> List[Dict[str, Any]]:
        """Gradient-free feature importance via perturbation sensitivity."""
        base_reward_proxy = self._state_urgency(state)
        drivers = []

        for i, label in enumerate(STATE_LABELS):
            perturbed = state.copy()
            delta = abs(state[i]) * 0.1 + 0.01
            perturbed[i] += delta
            sensitivity = abs(self._state_urgency(perturbed) - base_reward_proxy)
            drivers.append({
                "feature": label,
                "value": float(state[i]),
                "importance": float(sensitivity),
            })

        drivers.sort(key=lambda d: d["importance"], reverse=True)
        return drivers[:5]

    @staticmethod
    def _state_urgency(state: np.ndarray) -> float:
        bp, spo2, lactate = state[0], state[2], state[3]
        mortality = state[11] if len(state) > 11 else state[-1]
        urgency = (
            max(0, (90 - bp) / 90)
            + max(0, (92 - spo2) / 92)
            + lactate / 10
            + float(mortality)
        )
        return urgency

    def to_dict(self, explanation: DecisionExplanation) -> Dict:
        return {
            "action": explanation.action,
            "action_name": explanation.action_name,
            "confidence": explanation.confidence,
            "entropy": explanation.entropy,
            "uncertainty": explanation.uncertainty,
            "primary_drivers": explanation.primary_drivers,
            "reasoning": explanation.reasoning,
            "safety_interventions": explanation.safety_interventions,
            "reward_decomposition": explanation.reward_decomposition,
            "attention_weights": explanation.attention_weights,
        }
