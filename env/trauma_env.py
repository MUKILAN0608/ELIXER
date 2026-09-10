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
from env.constraints import (
    ObservationConstraintConfig,
    ObservationMaskManager,
    ResourceBudgetManager,
    ResourceConstraintConfig,
    ACTION_BLOOD_COST,
    ACTION_FLUID_COST,
)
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
        phenotype_preset: Optional[str] = None,
        use_safety: bool = False,
        use_hierarchical_safety: bool = True,
        integrate_safety_reward: bool = True,
        resource_constraints: Optional[ResourceConstraintConfig | dict] = None,
        observation_constraints: Optional[ObservationConstraintConfig | dict] = None,
        reward_mode: str = "full",
    ):

        super().__init__()

        if isinstance(resource_constraints, dict):
            resource_constraints = ResourceConstraintConfig.from_dict(resource_constraints)
        if isinstance(observation_constraints, dict):
            observation_constraints = ObservationConstraintConfig.from_dict(observation_constraints)

        self.patient = TraumaDigitalTwin(
            seed=seed, scenario=scenario, severity=severity,
            phenotype_preset=phenotype_preset,
        )
        self.max_steps = max_steps
        self.current_step = 0
        self.use_safety = use_safety
        self.integrate_safety_reward = integrate_safety_reward
        self._episode_seed = seed
        self.reward_mode = reward_mode

        self.resource_manager = ResourceBudgetManager(
            resource_constraints or ResourceConstraintConfig()
        )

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

        self.observation_manager = ObservationMaskManager(
            observation_constraints or ObservationConstraintConfig(),
            obs_dim=12,
            obs_low=self.observation_space.low.astype(np.float32),
            obs_high=self.observation_space.high.astype(np.float32),
        )

        if use_hierarchical_safety:
            self.safety = HierarchicalSafetyController()
        else:
            self.safety = RiskController()

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.current_step = 0
        if seed is not None:
            self._episode_seed = seed
        self.resource_manager.reset()
        self.observation_manager.reset(seed=self._episode_seed)

        if hasattr(self.safety, "reset"):
            self.safety.reset()
        elif hasattr(self.safety, "previous_action"):
            self.safety.previous_action = None

        state = self.patient.reset()
        obs, obs_info = self.observation_manager.process(state)

        return obs.astype(np.float32), {
            "phenotype": self.patient.get_phenotype(),
            **obs_info,
        }

    def step(self, action):

        self.current_step += 1
        original_action = int(action)
        resource_info: dict = {"resource_blocked": False, "resource_downgraded": False}

        action, resource_info = self.resource_manager.apply(original_action)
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
        self.resource_manager.record(int(action))

        reward, survival_dist = compute_reward(
            state,
            action=action,
            step=self.current_step,
            max_steps=self.max_steps,
            patient_params=self.patient.params,
            mode=self.reward_mode,
        )

        if self.use_safety and self.integrate_safety_reward:
            reward += safety_info.get("penalty", 0.0)
            if not isinstance(self.safety, HierarchicalSafetyController):
                risk_penalty, _ = self.safety.evaluate_risk(state)
                reward += risk_penalty

        truncated = self.current_step >= self.max_steps
        obs, obs_info = self.observation_manager.process(state)
        resource_summary = self.resource_manager.summary()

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
            "executed_action": int(action),
            "blood_usage_step": float(ACTION_BLOOD_COST[int(action)]),
            "fluid_usage_step": float(ACTION_FLUID_COST[int(action)]),
            "extended_state": self.patient.get_extended_state(),
            **resource_info,
            **resource_summary,
            **obs_info,
        }

        return (
            obs.astype(np.float32),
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
