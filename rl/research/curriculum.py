"""Curriculum learning over trauma severity levels."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from config.settings import CURRICULUM_ORDER, SEVERITY_LEVELS


@dataclass
class CurriculumScheduler:
    """Progressive difficulty curriculum over patient severity."""

    order: List[str] = field(default_factory=lambda: list(CURRICULUM_ORDER))
    episodes_per_level: int = 50
    current_level_idx: int = 0
    episode_count: int = 0

    @property
    def current_severity(self) -> str:
        return self.order[min(self.current_level_idx, len(self.order) - 1)]

    @property
    def current_trauma_range(self) -> float:
        return SEVERITY_LEVELS.get(self.current_severity, 0.5)

    def step_episode(self) -> Optional[str]:
        """Call after each episode; returns new severity if level advanced."""
        self.episode_count += 1
        if self.episode_count >= self.episodes_per_level:
            if self.current_level_idx < len(self.order) - 1:
                self.current_level_idx += 1
                self.episode_count = 0
                return self.current_severity
        return None

    def reset(self) -> None:
        self.current_level_idx = 0
        self.episode_count = 0
