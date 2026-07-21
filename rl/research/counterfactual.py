"""Counterfactual intervention evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np


@dataclass
class CounterfactualEvaluator:
    """
    Evaluate alternative interventions via digital twin rollouts.
    Supports explainability and policy analysis.
    """

    env: object
    rollout_steps: int = 5

    def evaluate_alternatives(
        self,
        state: np.ndarray,
        chosen_action: int,
        reward_fn: Callable,
    ) -> Dict[int, Dict]:
        """Roll out each alternative action and compare outcomes."""
        results = {}

        for action in range(6):
            # Clone env state for counterfactual rollout
            env_copy = _clone_env_state(self.env)
            cumulative_reward = 0.0
            trajectory = []

            obs = state.copy()
            for step in range(self.rollout_steps):
                next_obs, reward, term, trunc, info = env_copy.step(action)
                cumulative_reward += reward
                trajectory.append({
                    "step": step,
                    "bp": float(next_obs[0]),
                    "mortality": float(next_obs[11]) if len(next_obs) > 11 else float(next_obs[-1]),
                })
                obs = next_obs
                if term or trunc:
                    break

            results[action] = {
                "cumulative_reward": cumulative_reward,
                "trajectory": trajectory,
                "chosen": action == chosen_action,
            }

        return results

    def best_alternative(self, state, chosen_action, reward_fn) -> Dict:
        alts = self.evaluate_alternatives(state, chosen_action, reward_fn)
        best = max(alts, key=lambda a: alts[a]["cumulative_reward"])
        return {
            "chosen": chosen_action,
            "best": best,
            "regret": alts[best]["cumulative_reward"] - alts[chosen_action]["cumulative_reward"],
            "alternatives": alts,
        }


def _clone_env_state(env):
    """Shallow clone for counterfactual rollouts."""
    import copy
    return copy.deepcopy(env)
