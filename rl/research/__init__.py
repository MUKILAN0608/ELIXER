"""ELIXIR research extensions."""

from rl.research.registry import RESEARCH_REGISTRY, list_baselines, list_original_contributions
from rl.research.curriculum import CurriculumScheduler

__all__ = [
    "RESEARCH_REGISTRY",
    "list_baselines",
    "list_original_contributions",
    "CurriculumScheduler",
]
