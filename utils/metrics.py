import numpy as np
from typing import Dict, List, Optional

from simulator.digital_twin import TraumaDigitalTwin
from rl.reward import compute_reward


class MetricsTracker:
    """Extended episode metrics for research evaluation."""

    def __init__(self) -> None:
        self.reset()

    def reset(self):
        self.rewards: List[float] = []
        self.bp_values: List[float] = []
        self.shock_values: List[float] = []
        self.mortality_values: List[float] = []
        self.lactate_values: List[float] = []
        self.spo2_values: List[float] = []
        self.actions: List[int] = []
        self.safety_interventions: int = 0
        self.constraint_violations: int = 0
        self.survival_steps: int = 0

    def update(self, state, reward, action: Optional[int] = None, info: Optional[Dict] = None):
        self.rewards.append(float(reward))
        self.bp_values.append(float(state[0]))
        self.spo2_values.append(float(state[2]))
        self.lactate_values.append(float(state[3]))

        shock_index = float(state[10]) if len(state) > 10 else float(state[-1])
        self.shock_values.append(shock_index)
        self.mortality_values.append(float(state[-1]))
        self.survival_steps += 1

        if action is not None:
            self.actions.append(int(action))
        if info:
            self.safety_interventions += info.get("safety_interventions", 0)
            if info.get("constraint_violation"):
                self.constraint_violations += 1

    def compute_summary(self) -> Dict:
        if not self.rewards:
            return {
                "mean_bp": 0.0,
                "mean_shock": 0.0,
                "mean_mortality_risk": 0.0,
                "mean_lactate": 0.0,
                "mean_spo2": 0.0,
                "total_reward": 0.0,
                "survival_steps": 0,
                "safety_interventions": 0,
                "constraint_violations": 0,
                "blood_usage": 0,
                "fluid_usage": 0,
            }

        blood = sum([0, 0, 0, 1, 1, 2][a] for a in self.actions)
        fluid = sum([0, 500, 800, 300, 0, 600][a] for a in self.actions)

        return {
            "mean_bp": float(np.mean(self.bp_values)),
            "mean_shock": float(np.mean(self.shock_values)),
            "mean_mortality_risk": float(np.mean(self.mortality_values)),
            "mean_lactate": float(np.mean(self.lactate_values)),
            "mean_spo2": float(np.mean(self.spo2_values)),
            "total_reward": float(np.sum(self.rewards)),
            "survival_steps": int(self.survival_steps),
            "safety_interventions": self.safety_interventions,
            "constraint_violations": self.constraint_violations,
            "blood_usage": blood,
            "fluid_usage": fluid,
        }

    def reward_decomposition(self, state, action, patient_params=None) -> Dict[str, float]:
        """Decompose reward into components for explainability."""
        reward, _ = compute_reward(state, action=action, patient_params=patient_params)
        return {"total": reward}
