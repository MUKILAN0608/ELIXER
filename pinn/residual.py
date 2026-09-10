"""Neural residual dynamics Δf_θ for ELIXIR-PINN."""

from __future__ import annotations

from typing import Optional

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None

STATE_DIM = 12
ACTION_DIM = 6


if torch is not None:
    class ResidualTransitionModel(nn.Module):
        """Predicts state residual: s_{t+1} = f_DT(s,a) + Δf_θ(s,a)."""

        def __init__(self, state_dim: int = STATE_DIM, action_dim: int = ACTION_DIM, hidden: int = 128):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(state_dim + action_dim, hidden),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden, state_dim),
            )

        def forward(self, state: torch.Tensor, action_oh: torch.Tensor) -> torch.Tensor:
            x = torch.cat([state, action_oh], dim=-1)
            return self.net(x)

    class PureNeuralTransitionModel(nn.Module):
        """Baseline: predicts full next state without physics structure."""

        def __init__(self, state_dim: int = STATE_DIM, action_dim: int = ACTION_DIM, hidden: int = 128):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(state_dim + action_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, state_dim),
            )

        def forward(self, state: torch.Tensor, action_oh: torch.Tensor) -> torch.Tensor:
            x = torch.cat([state, action_oh], dim=-1)
            return self.net(x)
else:
    ResidualTransitionModel = None
    PureNeuralTransitionModel = None


def numpy_predict_residual(model, state: np.ndarray, action: int) -> np.ndarray:
    if torch is None or model is None:
        return np.zeros(STATE_DIM, dtype=np.float32)
    from pinn.constraints import action_onehot
    s = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
    a = torch.tensor(action_onehot(action), dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        delta = model(s, a).squeeze(0).numpy()
    return delta.astype(np.float32)
