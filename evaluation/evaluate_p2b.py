"""RL evaluation of P2B variants (spec §18, §19, §21, §27).

Loads RC-Safe-PPO, wraps it with a P2B policy adapter (A-H) and evaluates in
the ELIXIR environment under given resource / observation conditions.
Mirrors the canonical benchmark harness so results are comparable to the
existing RC-Safe-PPO numbers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from config.experiment import ELIXIRConfig
from experiments.benchmark import BenchmarkSuite
from experiments.env_factory import make_env_factory
from experiments.study_utils import _apply_checkpoint_to_config, load_trained_policy
from models.p2b_policy_adapter import build_p2b_variant

ABLATION_LADDER = ["A", "B", "C", "D", "E", "F", "G", "H"]


def _base_config(base: ELIXIRConfig, checkpoint: str, seed: int, regime: str, avail: float) -> ELIXIRConfig:
    cfg = ELIXIRConfig(**base.to_dict())
    cfg.seed = int(seed)
    cfg.resource_regime = regime
    cfg.observation_availability = avail
    cfg.observation_constraints = {
        "enabled": avail < 1.0,
        "availability": avail,
        "mask_mode": "derived",
        "mask_fill": "unknown",
    }
    cfg = _apply_checkpoint_to_config(cfg, checkpoint)
    cfg.checkpoint_path = checkpoint
    cfg.logging = dict(cfg.logging)
    cfg.logging["benchmark_checkpoint"] = checkpoint
    return cfg


def evaluate_variant(
    variant: str,
    base_config: ELIXIRConfig,
    checkpoint: str,
    seed: int,
    regime: str = "R0",
    avail: float = 1.0,
    dynamics_ckpt: Optional[str] = None,
    graph_path: str = "configs/physiological_graph.yaml",
) -> Dict[str, float]:
    cfg = _base_config(base_config, checkpoint, seed, regime, avail)
    trained = load_trained_policy(cfg)
    if trained is not None:
        base_policy = trained
        base_type = "rc_safe_ppo"
        stack = True
    else:
        # No trained RC-Safe-PPO checkpoint available in this environment.
        # Fall back to the deterministic clinical heuristic (spec §29 baseline).
        from experiments.benchmark import RuleBasedPolicy
        base_policy = RuleBasedPolicy()
        base_type = "heuristic_expert"
        stack = False
    policy = build_p2b_variant(
        variant, base_policy, graph_path=graph_path,
        checkpoint=dynamics_ckpt, observation_availability=avail,
    )
    suite = BenchmarkSuite(
        env_factory=make_env_factory(cfg, stack_transformer_history=stack),
        n_episodes=cfg.benchmark_episodes,
        max_steps=cfg.max_steps,
        use_safety=True,
        seed=cfg.seed,
    )
    result = suite._evaluate_policy(policy, f"P2B_{variant}")
    metrics = dict(result.metrics)
    metrics["base_policy"] = base_type
    return metrics


def evaluate_variant_multiseed(
    variant: str, base_config: ELIXIRConfig, checkpoint: str, seeds: List[int],
    regime: str = "R0", avail: float = 1.0, dynamics_ckpt: Optional[str] = None,
) -> Dict[str, Any]:
    from evaluation.statistics import seed_summary
    morts, viols = [], []
    base_type = None
    for seed in seeds:
        m = evaluate_variant(variant, base_config, checkpoint, seed, regime, avail, dynamics_ckpt)
        if "error" in m:
            continue
        base_type = m.get("base_policy", base_type)
        morts.append(m.get("mortality_rate", 1.0))
        viols.append(m.get("constraint_violations", 0.0))
    return {
        "mortality": seed_summary(morts),
        "constraint_violations": seed_summary(viols),
        "raw_mortality": morts,
        "base_policy": base_type,
    }
