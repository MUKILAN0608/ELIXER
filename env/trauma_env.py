# ============================================================
# ELIXIR Trauma RL Environment
# env/trauma_env.py
# Single + Vectorized Multi-Patient ICU Environment
# ============================================================

import gymnasium as gym
from gymnasium import spaces
from gymnasium.vector import SyncVectorEnv
import numpy as np

from simulator.digital_twin import TraumaDigitalTwin
from rl.reward import compute_reward


# ============================================================
# SINGLE PATIENT ENVIRONMENT
# ============================================================

class TraumaEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(self, max_steps=120):

        super().__init__()

        self.patient = TraumaDigitalTwin()
        self.max_steps = max_steps
        self.current_step = 0

        # --------------------------------------------------
        # Observation Space (12 clinical features)
        # --------------------------------------------------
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

        # treatment strategies
        self.action_space = spaces.Discrete(6)

    # --------------------------------------------------
    # RESET
    # --------------------------------------------------
    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.current_step = 0
        state = self.patient.reset()

        return state.astype(np.float32), {}

    # --------------------------------------------------
    # STEP
    # --------------------------------------------------
    def step(self, action):

        self.current_step += 1

        state, terminated = self.patient.step(action)

        reward, _ = compute_reward(
            state,
            action=action,
            step=self.current_step,
            max_steps=self.max_steps,
            patient_params=self.patient.params,
        )

        truncated = self.current_step >= self.max_steps

        info = {
            "bp": float(state[0]),
            "spo2": float(state[2]),
            "lactate": float(state[3]),
            "shock_index": float(state[10]),
            "mortality_risk": float(state[11]),
            "step": self.current_step,
        }

        return (
            state.astype(np.float32),
            float(reward),
            terminated,
            truncated,
            info,
        )

    def render(self):
        pass

    def close(self):
        pass


# ============================================================
# VECTORIZE MULTI-PATIENT ICU ENVIRONMENT
# ============================================================

def _make_env(max_steps):
    """
    Internal environment factory.
    Required for vector environments.
    """
    def _init():
        return TraumaEnv(max_steps=max_steps)
    return _init


def make_vector_env(num_envs=8, max_steps=120):
    """
    Creates parallel trauma environments (multi-patient ICU).

    Example:
        env = make_vector_env(8)
    """

    envs = [_make_env(max_steps) for _ in range(num_envs)]

    return SyncVectorEnv(envs)