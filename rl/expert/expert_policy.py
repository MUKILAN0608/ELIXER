"""Rule-based expert clinician policy for demonstration generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np


@dataclass
class ExpertPolicy:
    """
    Clinically-motivated rule-based expert for behavior cloning
    and offline RL pretraining.
    """

    conservative: bool = False
    name: str = "expert"

    def predict(self, state: np.ndarray, deterministic: bool = True) -> tuple:
        action = self._select_action(state)
        return action, None

    def _select_action(self, state: np.ndarray) -> int:
        bp = float(state[0])
        hr = float(state[1])
        spo2 = float(state[2])
        lactate = float(state[3])
        blood_loss = float(state[4])
        mortality = float(state[11]) if len(state) > 11 else float(state[-1])
        shock = float(state[10]) if len(state) > 10 else hr / max(bp, 1)

        # Emergency full resuscitation
        if bp < 55 or spo2 < 68 or mortality > 0.8:
            return 5

        # Severe hemorrhage with hypoxia
        if blood_loss > 8 and spo2 < 80:
            return 4

        # Hypotension with elevated lactate
        if bp < 70 and lactate > 6:
            return 3

        # Moderate shock — fluids + mild pressor
        if bp < 85 or shock > 1.2:
            return 2

        # Mild instability — fluid bolus
        if bp < 95 or lactate > 4:
            return 1

        # Stable — minimal intervention
        if self.conservative:
            return 0

        # Prophylactic low-level support if borderline
        if bp < 100 and lactate > 2.5:
            return 1

        return 0

    def generate_demonstrations(
        self,
        env,
        n_episodes: int = 100,
        seed: Optional[int] = None,
    ) -> list:
        """Generate synthetic clinician demonstration trajectories."""
        rng = np.random.default_rng(seed)
        trajectories = []

        for ep in range(n_episodes):
            state, _ = env.reset(seed=int(rng.integers(0, 2**31)))
            traj = {"states": [], "actions": [], "rewards": [], "dones": []}
            done = False
            step = 0

            while not done and step < 200:
                action, _ = self.predict(state)
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                traj["states"].append(state.copy())
                traj["actions"].append(action)
                traj["rewards"].append(reward)
                traj["dones"].append(done)

                state = next_state
                step += 1

            trajectories.append(traj)

        return trajectories
