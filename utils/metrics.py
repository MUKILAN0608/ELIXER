import numpy as np


class MetricsTracker:
    def __init__(self) -> None:
        self.reset()

    def reset(self):
        self.rewards = []
        self.bp_values = []
        self.shock_values = []
        self.mortality_values = []
        self.survival_steps = 0

    def update(self, state, reward):
        self.rewards.append(float(reward))
        self.bp_values.append(float(state[0]))

        shock_index = float(state[10]) if len(state) > 10 else float(state[-1])
        self.shock_values.append(shock_index)
        self.mortality_values.append(float(state[-1]))
        self.survival_steps += 1

    def compute_summary(self):
        if not self.rewards:
            return {
                "mean_bp": 0.0,
                "mean_shock": 0.0,
                "mean_mortality_risk": 0.0,
                "total_reward": 0.0,
                "survival_steps": 0,
            }

        return {
            "mean_bp": float(np.mean(self.bp_values)),
            "mean_shock": float(np.mean(self.shock_values)),
            "mean_mortality_risk": float(np.mean(self.mortality_values)),
            "total_reward": float(np.sum(self.rewards)),
            "survival_steps": int(self.survival_steps),
        }
