"""ELIXIR-PINN combined transition model f_PINN = f_DT + Δf_θ."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from pinn.constraints import PhysiologicalBounds, action_onehot
from pinn.physics import combined_pinn_loss
from pinn.residual import ACTION_DIM, STATE_DIM, ResidualTransitionModel, numpy_predict_residual
from pinn.uncertainty import MCDropoutUncertainty

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None


class SimulatorTransition:
    """Wrap TraumaDigitalTwin for one-step f_DT transitions."""

    def __init__(self, seed: int = 42):
        from simulator.digital_twin import TraumaDigitalTwin
        self._twin = TraumaDigitalTwin(seed=seed)
        self._state_to_internal = True

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            from simulator.digital_twin import TraumaDigitalTwin
            self._twin = TraumaDigitalTwin(seed=seed)
        return self._twin.reset()

    def step_dt(self, state: np.ndarray, action: int) -> Tuple[np.ndarray, bool]:
        """One simulator step from 12-dim observation state."""
        self._inject_state(state)
        next_obs, done = self._twin.step(int(action))
        return np.asarray(next_obs, dtype=np.float32), bool(done)

    def _inject_state(self, state: np.ndarray) -> None:
        """Approximate state injection for rollout (simulator is primary ground truth)."""
        s = self._twin.state
        obs = np.asarray(state, dtype=np.float32)
        s["bp"] = float(obs[0])
        s["hr"] = float(obs[1])
        s["spo2"] = float(obs[2])
        s["lactate"] = float(obs[3])
        s["blood_loss"] = float(obs[4])
        s["gcs"] = float(obs[5])
        s["urine_output"] = float(obs[6])
        s["organ_stress"] = float(obs[7])
        s["reserve"] = float(obs[8])
        s["microcirculation"] = float(obs[9])
        s["mortality_risk"] = float(obs[11])


class ELIXIRPINN:
    """
    Physics-informed residual model:
        f_PINN(s, a) = f_DT(s, a) + Δf_θ(s, a)
    """

    def __init__(
        self,
        residual_model: Optional[object] = None,
        bounds: Optional[PhysiologicalBounds] = None,
        uncertainty: Optional[MCDropoutUncertainty] = None,
        device: str = "cpu",
    ):
        self.bounds = bounds or PhysiologicalBounds.default()
        self.device = device
        if torch is not None and residual_model is None:
            self.residual = ResidualTransitionModel().to(device)
        else:
            self.residual = residual_model
        self.uncertainty = uncertainty or MCDropoutUncertainty(self.residual)
        self.sim = SimulatorTransition()

    def predict(
        self,
        state: np.ndarray,
        action: int,
        use_simulator: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Returns (next_state, per_dim_uncertainty, total_uncertainty).
        """
        state = self.bounds.clip(np.asarray(state, dtype=np.float32))
        if use_simulator:
            sim_next, _ = self.sim.step_dt(state, action)
        else:
            sim_next = state.copy()

        if torch is not None and self.residual is not None:
            delta = numpy_predict_residual(self.residual, state, action)
            pinn_next = self.bounds.clip(sim_next + delta)
            _, var = self.uncertainty.predict(state, action)
            total_u = float(np.mean(var))
            return pinn_next, var, total_u

        return sim_next, np.zeros(STATE_DIM, dtype=np.float32), 0.0

    def train_step(
        self,
        batch_states: np.ndarray,
        batch_actions: np.ndarray,
        batch_next: np.ndarray,
        optimizer,
        loss_weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        if torch is None or self.residual is None:
            return {"total": 0.0}

        self.residual.train()
        states_t = torch.tensor(batch_states, dtype=torch.float32, device=self.device)
        actions_oh = torch.zeros(len(batch_actions), ACTION_DIM, device=self.device)
        for i, a in enumerate(batch_actions):
            actions_oh[i, int(a)] = 1.0
        targets_t = torch.tensor(batch_next, dtype=torch.float32, device=self.device)

        delta_pred = self.residual(states_t, actions_oh)
        # Target residual = s' - f_DT(s,a) approximated from collected data
        # batch_next already IS simulator ground truth; residual target = next - state (proxy)
        residual_target = targets_t - states_t
        pred_next = states_t + delta_pred

        loss_vals = []
        for i in range(len(batch_states)):
            lv = combined_pinn_loss(
                pred_next[i].detach().cpu().numpy(),
                batch_next[i],
                batch_states[i],
                batch_next[i],
                weights=loss_weights,
            )
            loss_vals.append(lv["total"])

        mse = nn.functional.mse_loss(delta_pred, residual_target)
        physics_pen = torch.tensor(np.mean(loss_vals), dtype=torch.float32, device=self.device)
        loss = mse + 0.1 * physics_pen

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return {"total": float(loss.item()), "mse": float(mse.item()), "physics": float(physics_pen.item())}

    def save(self, path: str) -> None:
        if torch is None or self.residual is None:
            return
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.residual.state_dict(), path)

    def load(self, path: str) -> None:
        if torch is None or self.residual is None:
            return
        self.residual.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
        self.residual.eval()

    @staticmethod
    def collect_transitions(n_episodes: int = 50, max_steps: int = 120, seed: int = 42):
        """Collect (s, a, s') from simulator for PINN training."""
        sim = SimulatorTransition(seed=seed)
        states, actions, next_states = [], [], []
        rng = np.random.default_rng(seed)
        for ep in range(n_episodes):
            s = sim.reset(seed=int(rng.integers(0, 2**31)))
            for _ in range(max_steps):
                a = int(rng.integers(0, ACTION_DIM))
                s_next, done = sim.step_dt(s, a)
                states.append(s.copy())
                actions.append(a)
                next_states.append(s_next.copy())
                s = s_next
                if done:
                    break
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(next_states, dtype=np.float32),
        )
