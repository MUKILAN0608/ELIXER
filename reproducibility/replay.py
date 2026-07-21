"""Deterministic episode replay from logged trajectories."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class TrajectoryStep:
    step: int
    state: List[float]
    action: int
    reward: float
    info: Dict


@dataclass
class EpisodeReplay:
    """Store and replay deterministic episode trajectories."""

    steps: List[TrajectoryStep]

    def save(self, path: str) -> None:
        data = [
            {"step": s.step, "state": s.state, "action": s.action,
             "reward": s.reward, "info": s.info}
            for s in self.steps
        ]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "EpisodeReplay":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        steps = [
            TrajectoryStep(
                step=d["step"], state=d["state"], action=d["action"],
                reward=d["reward"], info=d.get("info", {}),
            )
            for d in data
        ]
        return cls(steps=steps)

    def verify_replay(self, env, policy_fn, tolerance: float = 1e-4) -> bool:
        """Verify deterministic replay matches original trajectory."""
        state, _ = env.reset()
        for ts in self.steps:
            action = policy_fn(state)
            if action != ts.action:
                return False
            state, reward, term, trunc, info = env.step(action)
            if abs(reward - ts.reward) > tolerance:
                return False
            if term or trunc:
                break
        return True
