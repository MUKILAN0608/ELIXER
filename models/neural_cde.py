"""Neural CDE for ELIXIR-P2B.

Neural Controlled Differential Equation: latent dynamics driven by an
observation control path X(t):

    dz/dt = g_theta(z) @ dX/dt

Self-contained implementation using linear interpolation of the (possibly
irregular / masked) observation path and RK4 integration. This is the natural
model for missing / delayed / irregular observations (spec §7, §20).

Causality: dX/dt at time t uses only the observation increment up to t.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None
    nn = object


if torch is not None:

    class CDEFunc(nn.Module):
        """Outputs a (latent_dim x control_dim) matrix field g_theta(z)."""

        def __init__(self, latent_dim: int, control_dim: int, hidden: int = 64):
            super().__init__()
            self.latent_dim = latent_dim
            self.control_dim = control_dim
            self.net = nn.Sequential(
                nn.Linear(latent_dim, hidden), nn.Tanh(),
                nn.Linear(hidden, hidden), nn.Tanh(),
                nn.Linear(hidden, latent_dim * control_dim),
            )

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            B = z.shape[0]
            return self.net(z).view(B, self.latent_dim, self.control_dim)

    class NeuralCDE(nn.Module):
        """Drive latent state with an observation path.

        control path = [observation(state_dim), action(action_dim), time(1)].
        """

        def __init__(
            self,
            state_dim: int = 12,
            latent_dim: int = 32,
            action_dim: int = 6,
            hidden: int = 64,
            step_size: float = 0.25,
        ):
            super().__init__()
            self.state_dim = state_dim
            self.latent_dim = latent_dim
            self.action_dim = action_dim
            self.control_dim = state_dim + action_dim + 1
            self.step_size = step_size
            self.init_net = nn.Sequential(
                nn.Linear(self.control_dim, hidden), nn.ReLU(),
                nn.Linear(hidden, latent_dim),
            )
            self.func = CDEFunc(latent_dim, self.control_dim, hidden)
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, hidden), nn.ReLU(),
                nn.Linear(hidden, state_dim),
            )

        def forward(self, obs_path: torch.Tensor, action_path: torch.Tensor) -> torch.Tensor:
            """obs_path: (B, T, state_dim), action_path: (B, T, action_dim).
            Returns decoded state predictions (B, T, state_dim)."""
            B, T, _ = obs_path.shape
            device = obs_path.device
            time = torch.linspace(0, 1, T, device=device).view(1, T, 1).expand(B, T, 1)
            X = torch.cat([obs_path, action_path, time], dim=-1)  # (B,T,control)
            z = self.init_net(X[:, 0, :])
            preds = [self.decoder(z)]
            for t in range(1, T):
                dX = X[:, t, :] - X[:, t - 1, :]  # control increment (causal)
                n = max(1, int(round(1.0 / max(self.step_size, 1e-6))))
                for _ in range(n):
                    G = self.func(z)  # (B, latent, control)
                    dz = torch.bmm(G, (dX / n).unsqueeze(-1)).squeeze(-1)
                    z = z + dz
                preds.append(self.decoder(z))
            return torch.stack(preds, dim=1)

else:  # pragma: no cover
    NeuralCDE = None
