"""Neural ODE latent dynamics for ELIXIR-P2B.

dz/dt = f_theta(z, a, t)

Uses torchdiffeq if available (established differentiable solver), otherwise
falls back to a differentiable fixed-step RK4/Euler integrator.

Causality: the ODE only receives z0 (available at time t) and the action
sequence to apply forward. It never consumes future observations.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None
    nn = object

try:
    from torchdiffeq import odeint as _odeint
    _HAS_TORCHDIFFEQ = True
except ImportError:  # pragma: no cover
    _odeint = None
    _HAS_TORCHDIFFEQ = False


if torch is not None:

    class ODEFunc(nn.Module):
        """Latent vector field f_theta(z, a) — action held constant over a step."""

        def __init__(self, latent_dim: int, action_dim: int = 6, hidden: int = 64):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(latent_dim + action_dim, hidden),
                nn.Tanh(),
                nn.Linear(hidden, hidden),
                nn.Tanh(),
                nn.Linear(hidden, latent_dim),
            )
            self._action: Optional[torch.Tensor] = None

        def set_action(self, action_oh: torch.Tensor) -> None:
            self._action = action_oh

        def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            a = self._action
            if a is None:
                a = torch.zeros(z.shape[0], 6, device=z.device)
            return self.net(torch.cat([z, a], dim=-1))

    def _rk4_step(func, t, z, dt):
        k1 = func(t, z)
        k2 = func(t + dt / 2, z + dt / 2 * k1)
        k3 = func(t + dt / 2, z + dt / 2 * k2)
        k4 = func(t + dt, z + dt * k3)
        return z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def _euler_step(func, t, z, dt):
        return z + dt * func(t, z)

    def integrate(func, z0, t_grid, solver: str = "rk4", step_size: float = 0.25):
        """Integrate dz/dt over t_grid. Returns (T, B, latent)."""
        if _HAS_TORCHDIFFEQ and solver in ("dopri5", "rk4", "euler"):
            method = "dopri5" if solver == "dopri5" else ("rk4" if solver == "rk4" else "euler")
            try:
                return _odeint(func, z0, t_grid, method=method,
                               options=None if method == "dopri5" else {"step_size": step_size})
            except Exception:
                pass
        # manual fallback
        stepper = _rk4_step if solver != "euler" else _euler_step
        outs = [z0]
        z = z0
        for i in range(1, len(t_grid)):
            t0, t1 = t_grid[i - 1], t_grid[i]
            span = float(t1 - t0)
            n = max(1, int(round(span / step_size)))
            dt = span / n
            tt = t0
            for _ in range(n):
                z = stepper(func, tt, z, dt)
                tt = tt + dt
            outs.append(z)
        return torch.stack(outs, dim=0)

    class NeuralODE(nn.Module):
        """Encode observation -> latent, integrate, decode -> state predictions."""

        def __init__(
            self,
            state_dim: int = 12,
            latent_dim: int = 32,
            action_dim: int = 6,
            hidden: int = 64,
            solver: str = "rk4",
            step_size: float = 0.25,
            cond_dim: int = 0,
        ):
            super().__init__()
            self.state_dim = state_dim
            self.latent_dim = latent_dim
            self.solver = solver
            self.step_size = step_size
            self.encoder = nn.Sequential(
                nn.Linear(state_dim + cond_dim, hidden), nn.ReLU(),
                nn.Linear(hidden, latent_dim),
            )
            self.func = ODEFunc(latent_dim, action_dim, hidden)
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, hidden), nn.ReLU(),
                nn.Linear(hidden, state_dim),
            )

        def encode(self, state: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
            if cond is not None:
                state = torch.cat([state, cond], dim=-1)
            return self.encoder(state)

        def forward(
            self,
            state0: torch.Tensor,
            action_seq: torch.Tensor,
            horizon: int,
            cond: Optional[torch.Tensor] = None,
            dt: float = 1.0,
        ) -> torch.Tensor:
            """Roll out `horizon` steps. action_seq: (B, horizon, action_dim).
            Returns predicted states (B, horizon, state_dim)."""
            z = self.encode(state0, cond)
            preds = []
            t_grid = torch.tensor([0.0, dt], device=state0.device)
            for h in range(horizon):
                self.func.set_action(action_seq[:, h, :])
                traj = integrate(self.func, z, t_grid, self.solver, self.step_size)
                z = traj[-1]
                preds.append(self.decoder(z))
            return torch.stack(preds, dim=1)

else:  # pragma: no cover
    NeuralODE = None
    def integrate(*a, **k):
        return None


def torchdiffeq_available() -> bool:
    return _HAS_TORCHDIFFEQ
