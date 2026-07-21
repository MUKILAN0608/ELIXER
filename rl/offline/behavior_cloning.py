"""Behavior cloning and offline RL pretraining."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    torch = None


@dataclass
class BehaviorCloningAgent:
    """Simple BC agent for offline pretraining from expert demonstrations."""

    state_dim: int = 12
    action_dim: int = 6
    hidden_dim: int = 128
    lr: float = 1e-3

    def __post_init__(self):
        if torch is None:
            self.model = None
            return
        self.model = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.action_dim),
        )
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        self.criterion = nn.CrossEntropyLoss()

    def train(self, trajectories: list, epochs: int = 50, batch_size: int = 64) -> float:
        if torch is None or self.model is None:
            return 0.0

        states, actions = [], []
        for traj in trajectories:
            states.extend(traj["states"])
            actions.extend(traj["actions"])

        X = torch.tensor(np.array(states), dtype=torch.float32)
        y = torch.tensor(actions, dtype=torch.long)
        loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True)

        self.model.train()
        total_loss = 0.0
        for _ in range(epochs):
            for batch_x, batch_y in loader:
                self.optimizer.zero_grad()
                logits = self.model(batch_x)
                loss = self.criterion(logits, batch_y)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()

        return total_loss / max(len(loader) * epochs, 1)

    def predict(self, state, deterministic: bool = True):
        if self.model is None:
            return np.random.randint(0, self.action_dim), None
        self.model.eval()
        with torch.no_grad():
            x = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            logits = self.model(x)
            if deterministic:
                action = logits.argmax(dim=-1).item()
            else:
                probs = torch.softmax(logits, dim=-1)
                action = torch.multinomial(probs, 1).item()
        return action, None

    def save(self, path: str) -> None:
        if self.model is not None:
            torch.save(self.model.state_dict(), path)

    def load(self, path: str) -> None:
        if self.model is not None:
            self.model.load_state_dict(torch.load(path, weights_only=True))
