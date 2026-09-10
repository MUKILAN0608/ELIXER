"""Physics-informed state reconstruction from partial observation history."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from pinn.constraints import PhysiologicalBounds
from pinn.model import ELIXIRPINN
from pinn.residual import STATE_DIM

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None


if torch is not None:
    class StateReconstructor(nn.Module):
        """
        Temporal encoder mapping observation history -> latent physiological state.
        Input: flattened (seq_len * state_dim) masked observations + actions.
        """

        def __init__(self, state_dim: int = STATE_DIM, seq_len: int = 4, hidden: int = 128):
            super().__init__()
            self.seq_len = seq_len
            self.state_dim = state_dim
            self.net = nn.Sequential(
                nn.Linear(seq_len * state_dim + seq_len, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, state_dim),
            )

        def forward(self, obs_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
            x = torch.cat([obs_seq.flatten(1), act_seq.flatten(1)], dim=-1)
            return self.net(x)


class PINNStateReconstructor:
    """Combines learned reconstruction with PINN physics consistency."""

    def __init__(
        self,
        pinn: Optional[ELIXIRPINN] = None,
        seq_len: int = 4,
        bounds: Optional[PhysiologicalBounds] = None,
    ):
        self.pinn = pinn or ELIXIRPINN()
        self.bounds = bounds or PhysiologicalBounds.default()
        self.seq_len = seq_len
        if torch is not None:
            self.encoder = StateReconstructor(seq_len=seq_len)
        else:
            self.encoder = None
        self._obs_buffer: list = []
        self._act_buffer: list = []

    def reset(self):
        self._obs_buffer.clear()
        self._act_buffer.clear()

    def update(self, obs: np.ndarray, action: int):
        self._obs_buffer.append(np.asarray(obs, dtype=np.float32))
        self._act_buffer.append(int(action))
        if len(self._obs_buffer) > self.seq_len:
            self._obs_buffer.pop(0)
            self._act_buffer.pop(0)

    def reconstruct(self) -> np.ndarray:
        if not self._obs_buffer:
            return np.zeros(STATE_DIM, dtype=np.float32)
        if self.encoder is None or torch is None:
            return self.bounds.clip(self._obs_buffer[-1][-STATE_DIM:])

        obs = np.stack(self._obs_buffer[-self.seq_len:])
        acts = np.array(self._act_buffer[-self.seq_len:], dtype=np.float32)
        while len(obs) < self.seq_len:
            obs = np.vstack([obs[0:1], obs])
            acts = np.concatenate([[0], acts])

        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        acts_t = torch.tensor(acts, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            est = self.encoder(obs_t, acts_t).squeeze(0).numpy()
        return self.bounds.clip(est)
