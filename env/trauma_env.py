# ============================================================
# ELIXIR Trauma RL Environment
# env/trauma_env.py
# Single + Vectorized Multi-Patient ICU Environment
# ============================================================

from __future__ import annotations

from typing import Optional

import gymnasium as gym
from gymnasium import spaces
from gymnasium.vector import SyncVectorEnv
import numpy as np

from config.settings import MAX_TIME
from simulator.digital_twin import TraumaDigitalTwin
from rl.reward import compute_reward
from safety.hierarchical import HierarchicalSafetyController
from safety.constraints import safe_action
from safety.risk_controller import RiskController


class TraumaEnv(gym.Env):

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        max_steps: int = MAX_TIME,
        seed: Optional[int] = None,
        scenario: Optional[str] = None,
        severity: Optional[str] = None,
        use_safety: bool = False,
        use_hierarchical_safety: bool = True,
        integrate_safety_reward: bool = True,
    ):

        super().__init__()

        self.patient = TraumaDigitalTwin(
            seed=seed, scenario=scenario, severity=severity,
        )
        self.max_steps = max_steps
        self.current_step = 0
        self.use_safety = use_safety
        self.integrate_safety_reward = integrate_safety_reward

        if use_hierarchical_safety:
            self.safety = HierarchicalSafetyController()
        else:
            self.safety = RiskController()

        self.observation_space = spaces.Box(
            low=np.array([
                0, 0, 0, 0, 0,
                3, 0, 0, 0, 0,
                0, 0
            ], dtype=np.float32),
            high=np.array([
                200, 220, 100, 20, 50,
                15, 300, 5, 1, 1,
                5, 1
            ], dtype=np.float32),
            dtype=np.float32
        )

        self.action_space = spaces.Discrete(6)

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.current_step = 0
        if hasattr(self.safety, "reset"):
            self.safety.reset()
        elif hasattr(self.safety, "previous_action"):
            self.safety.previous_action = None

        state = self.patient.reset()

        return state.astype(np.float32), {
            "phenotype": self.patient.get_phenotype(),
        }

    def step(self, action):

        self.current_step += 1
        original_action = int(action)
        safety_info = {"penalty": 0.0, "interventions": []}

        if self.use_safety:
            if isinstance(self.safety, HierarchicalSafetyController):
                action, safety_info = self.safety.enforce_safety(
                    action, self.patient.get_state()
                )
            else:
                action = self.safety.enforce_safety(
                    action, self.patient.get_state()
                )

        state, terminated = self.patient.step(action)

        reward, survival_dist = compute_reward(
            state,
            action=action,
            step=self.current_step,
            max_steps=self.max_steps,
            patient_params=self.patient.params,
        )

        if self.use_safety and self.integrate_safety_reward:
            reward += safety_info.get("penalty", 0.0)
            if not isinstance(self.safety, HierarchicalSafetyController):
                risk_penalty, _ = self.safety.evaluate_risk(state)
                reward += risk_penalty

        truncated = self.current_step >= self.max_steps

        info = {
            "bp": float(state[0]),
            "hr": float(state[1]),
            "spo2": float(state[2]),
            "lactate": float(state[3]),
            "shock_index": float(state[10]),
            "mortality_risk": float(state[11]),
            "step": self.current_step,
            "survival_distribution": survival_dist,
            "safety_penalty": safety_info.get("penalty", 0.0),
            "safety_interventions": len(safety_info.get("interventions", [])),
            "safety_details": safety_info.get("interventions", []),
            "constraint_violation": int(action) != original_action,
            "original_action": original_action,
            "safe_action": int(action),
            "extended_state": self.patient.get_extended_state(),
        }

        return (
            state.astype(np.float32),
            float(reward),
            terminated,
            truncated,
            info,
        )

    def render(self):
        s = self.patient.get_state()
        print(
            f"Step {self.current_step}: BP={s[0]:.0f} HR={s[1]:.0f} "
            f"SpO2={s[2]:.0f} Lac={s[3]:.1f} Mort={s[11]:.2f}"
        )

    def close(self):
        pass


def _make_env(max_steps, **kwargs):
    def _init():
        return TraumaEnv(max_steps=max_steps, **kwargs)
    return _init


def make_vector_env(num_envs=8, max_steps=120, **kwargs):
    envs = [_make_env(max_steps, **kwargs) for _ in range(num_envs)]
    return SyncVectorEnv(envs)
