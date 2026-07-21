"""Simple learned world model for planning-based action selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None


if torch is not None:
    class DynamicsModel(nn.Module):
        def __init__(self, state_dim: int = 12, action_dim: int = 6, hidden: int = 128):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(state_dim + action_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, state_dim),
            )

        def forward(self, state, action_onehot):
            x = torch.cat([state, action_onehot], dim=-1)
            return self.net(x)


@dataclass
class WorldModelPlanner:
    """One-step lookahead planner using learned dynamics."""

    state_dim: int = 12
    action_dim: int = 6
    horizon: int = 3
    model: Optional[object] = None

    def __post_init__(self):
        if torch is not None and self.model is None:
            self.model = DynamicsModel(self.state_dim, self.action_dim)

    def plan(self, state: np.ndarray, reward_fn) -> int:
        if self.model is None or torch is None:
            return 0

        best_action, best_value = 0, -float("inf")
        state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)

        for a in range(self.action_dim):
            action_oh = torch.zeros(1, self.action_dim)
            action_oh[0, a] = 1.0
            predicted = self.model(state_t, action_oh).detach().numpy()[0]
            value = reward_fn(predicted, action=a)[0]
            if value > best_value:
                best_value = value
                best_action = a

        return best_action

    def train_step(self, states, actions, next_states, optimizer) -> float:
        if self.model is None or torch is None:
            return 0.0
        action_oh = torch.zeros(len(actions), self.action_dim)
        for i, a in enumerate(actions):
            action_oh[i, a] = 1.0
        pred = self.model(
            torch.tensor(states, dtype=torch.float32),
            action_oh,
        )
        target = torch.tensor(next_states, dtype=torch.float32)
        loss = nn.functional.mse_loss(pred, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.item()
