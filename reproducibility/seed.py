"""Global seed management and deterministic experiment control."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@dataclass
class SeedManager:
    """Centralized reproducibility control for all random sources."""

    seed: int = 42
    deterministic: bool = True
    _initialized: bool = field(default=False, init=False)

    def set_all(self) -> None:
        random.seed(self.seed)
        np.random.seed(self.seed)
        os.environ["PYTHONHASHSEED"] = str(self.seed)

        if torch is not None:
            torch.manual_seed(self.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.seed)
            if self.deterministic:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False

        self._initialized = True

    def make_rng(self) -> np.random.Generator:
        return np.random.default_rng(self.seed)

    def fork(self, offset: int = 0) -> "SeedManager":
        return SeedManager(seed=self.seed + offset, deterministic=self.deterministic)


def set_global_seed(seed: int = 42, deterministic: bool = True) -> SeedManager:
    """Backward-compatible global seed setter."""
    mgr = SeedManager(seed=seed, deterministic=deterministic)
    mgr.set_all()
    return mgr
