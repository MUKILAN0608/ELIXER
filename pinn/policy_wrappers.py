"""Policy wrappers for ELIXIR-PINN benchmark variants A–E."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from pinn.constraints import action_onehot
from pinn.model import ELIXIRPINN
from pinn.residual import PureNeuralTransitionModel, STATE_DIM
from pinn.state_reconstruction import PINNStateReconstructor

try:
    import torch
except ImportError:
    torch = None


def _clinical_state(state: np.ndarray) -> np.ndarray:
    return np.asarray(state[-STATE_DIM:], dtype=np.float32) if len(state) > STATE_DIM else np.asarray(state, dtype=np.float32)


class LearnedDynamicsPolicy:
    """Variant B: RC-Safe-PPO + learned dynamics (pure neural, no physics)."""

    def __init__(self, base_policy: Any, dynamics: Optional[PureNeuralTransitionModel] = None):
        self.base = base_policy
        self.dynamics = dynamics or PureNeuralTransitionModel()
        self._trained = False

    def fit_on_transitions(self, states, actions, next_states, steps: int = 50) -> None:
        if torch is None:
            return
        opt = torch.optim.Adam(self.dynamics.parameters(), lr=1e-3)
        n = len(states)
        for _ in range(steps):
            idx = np.random.choice(n, min(64, n), replace=False)
            st = torch.tensor(states[idx], dtype=torch.float32)
            ah = torch.stack([torch.tensor(action_onehot(int(a)), dtype=torch.float32) for a in actions[idx]])
            tgt = torch.tensor(next_states[idx], dtype=torch.float32)
            pred = self.dynamics(st, ah)
            loss = torch.nn.functional.mse_loss(pred, tgt)
            opt.zero_grad()
            loss.backward()
            opt.step()
        self._trained = True

    def _predicted_mortality(self, state: np.ndarray, action: int) -> float:
        if torch is None:
            return 0.0
        st = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        ah = torch.tensor(action_onehot(int(action)), dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            nxt = self.dynamics(st, ah).squeeze(0).numpy()
        return float(nxt[11]) if len(nxt) > 11 else 0.0

    def predict(self, state, deterministic=True):
        proposed, _ = self.base.predict(state, deterministic=deterministic)
        clinical = _clinical_state(state)
        risk = self._predicted_mortality(clinical, int(proposed))
        if risk <= 0.85:
            return int(proposed), None
        for fallback in [0, 1, 2]:
            if self._predicted_mortality(clinical, fallback) <= 0.85:
                return fallback, None
        return 0, None

    def reset(self):
        if hasattr(self.base, "reset"):
            self.base.reset()


class PINNReconstructionPolicy:
    """Variant C: RC-Safe-PPO + PINN state reconstruction under partial obs."""

    def __init__(self, base_policy: Any, pinn: Optional[ELIXIRPINN] = None, seq_len: int = 4):
        self.base = base_policy
        self.reconstructor = PINNStateReconstructor(pinn=pinn or ELIXIRPINN(), seq_len=seq_len)
        self._last_action = 0

    def predict(self, state, deterministic=True):
        clinical = _clinical_state(state)
        self.reconstructor.update(clinical, self._last_action)
        est = self.reconstructor.reconstruct()
        if len(state) > STATE_DIM:
            augmented = state.copy()
            augmented[-STATE_DIM:] = est
            action, _ = self.base.predict(augmented, deterministic=deterministic)
        else:
            action, _ = self.base.predict(est, deterministic=deterministic)
        self._last_action = int(action)
        return int(action), None

    def reset(self):
        self.reconstructor.reset()
        self._last_action = 0
        if hasattr(self.base, "reset"):
            self.base.reset()
