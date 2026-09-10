"""Pharmacokinetic delay buffers for delayed intervention effects."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np


@dataclass
class DrugBuffer:
    """First-order delay queue modeling treatment onset latency."""

    delay: int
    buffer: list = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.buffer:
            self.buffer = [0.0] * self.delay

    def push(self, value: float) -> float:
        self.buffer.append(float(value))
        return float(self.buffer.pop(0))


@dataclass
class PharmacokineticModel:
    """Multi-compartment pharmacokinetic delay system."""

    delays: Dict[str, int] = field(default_factory=lambda: {
        "fluid": 1,
        "vaso": 2,
        "blood": 3,
    })

    def __post_init__(self) -> None:
        self.buffers = {k: DrugBuffer(delay=v) for k, v in self.delays.items()}

    def apply(self, action: Dict[str, float]) -> Dict[str, float]:
        return {
            "fluid": self.buffers["fluid"].push(action.get("fluid", 0.0)),
            "vaso": self.buffers["vaso"].push(action.get("vaso", 0.0)),
            "blood": self.buffers["blood"].push(action.get("transfusion", 0.0)),
            "fio2": float(action.get("fio2", 21.0)),
        }

    @classmethod
    def from_config(cls, config: Dict) -> "PharmacokineticModel":
        return cls(delays=dict(config))
