"""Robustness evaluation for ELIXIR-P2B (spec §21, §22).

Coupled resource x observation grid over selected variants; produces the data
backing the robustness heatmap figures.
"""

from __future__ import annotations

from typing import Any, Dict, List

from config.experiment import ELIXIRConfig
from evaluation.evaluate_p2b import evaluate_variant_multiseed


def resource_observation_grid(
    variants: List[str],
    base_config: ELIXIRConfig,
    checkpoint: str,
    seeds: List[int],
    resource_levels: List[str],
    observation_levels: List[float],
    dynamics_ckpt: str = None,
) -> Dict[str, Any]:
    grid: Dict[str, Any] = {}
    for regime in resource_levels:
        for avail in observation_levels:
            cell = f"{regime}_obs{avail}"
            grid[cell] = {}
            for v in variants:
                grid[cell][v] = evaluate_variant_multiseed(
                    v, base_config, checkpoint, seeds, regime, avail, dynamics_ckpt
                )
    return grid
