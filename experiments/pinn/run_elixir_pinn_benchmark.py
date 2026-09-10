#!/usr/bin/env python3
"""
Mandatory PINN vs non-PINN comparison (Phase 21).

A: RC-Safe-PPO
B: RC-Safe-PPO + learned dynamics (pure neural)
C: RC-Safe-PPO + PINN reconstruction
D: RC-Safe-PPO + PINN + uncertainty
E: RC-Safe-PPO + PINN + shield
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from config.experiment import ELIXIRConfig
from experiments.study_utils import _apply_checkpoint_to_config, experiment_output_dir, load_trained_policy, save_study_artifacts
from experiments.env_factory import make_env_factory
from experiments.benchmark import BenchmarkSuite
from pinn.model import ELIXIRPINN
from pinn.policy_wrappers import LearnedDynamicsPolicy, PINNReconstructionPolicy
from safety.physics_shield import PhysicsAwareShield, PINNShieldedPolicy
from safety.uncertainty_shield import UncertaintyShield, UncertaintyShieldedPolicy

VARIANTS: List[Tuple[str, str]] = [
    ("A_rc_safe_ppo", "baseline"),
    ("B_learned_dynamics", "learned"),
    ("C_pinn_reconstruction", "pinn_recon"),
    ("D_pinn_uncertainty", "uncertainty"),
    ("E_pinn_shield", "shield"),
]


def _wrap_policy(base, variant: str, pinn: ELIXIRPINN, learned: LearnedDynamicsPolicy):
    if variant == "baseline":
        return base
    if variant == "learned":
        learned.base = base
        return learned
    if variant == "pinn_recon":
        return PINNReconstructionPolicy(base, pinn=pinn)
    if variant == "uncertainty":
        return UncertaintyShieldedPolicy(base, UncertaintyShield(pinn=pinn))
    if variant == "shield":
        return PINNShieldedPolicy(base, PhysicsAwareShield(pinn=pinn))
    return base


def _eval_variant(
    config: ELIXIRConfig,
    variant_key: str,
    variant_mode: str,
    pinn: ELIXIRPINN,
    learned: LearnedDynamicsPolicy,
) -> Dict[str, float]:
    ckpt = config.logging.get("rc_checkpoint", "models/resource_aware_mixed/adaptive_safe_ppo.zip")
    cfg = _apply_checkpoint_to_config(config, ckpt)
    cfg.checkpoint_path = ckpt
    cfg.logging = dict(cfg.logging)
    cfg.logging["benchmark_checkpoint"] = ckpt

    trained = load_trained_policy(cfg)
    if trained is None:
        return {"error": "checkpoint missing"}

    policy = _wrap_policy(trained, variant_mode, pinn, learned)
    suite = BenchmarkSuite(
        env_factory=make_env_factory(cfg, stack_transformer_history=True),
        n_episodes=config.benchmark_episodes,
        max_steps=config.max_steps,
        use_safety=True,
        seed=config.seed,
    )
    result = suite._evaluate_policy(policy, variant_key)
    metrics = dict(result.metrics)
    if hasattr(policy, "shield"):
        sm = policy.shield.metrics
        if callable(sm):
            metrics.update(sm())
        elif hasattr(sm, "to_dict"):
            metrics.update(sm.to_dict())
    return metrics


def run_elixir_pinn_benchmark(config: ELIXIRConfig) -> Dict[str, Any]:
    pinn = ELIXIRPINN()
    ckpt = ROOT / (config.logging.get("pinn_checkpoint") or "models/pinn/elixir_pinn_residual.pt")
    if ckpt.exists():
        pinn.load(str(ckpt))

    learned = LearnedDynamicsPolicy(None)
    states, actions, next_states = ELIXIRPINN.collect_transitions(
        n_episodes=int(config.hyperparameters.get("pinn_episodes", 50)),
        seed=int(config.seed),
    )
    learned.fit_on_transitions(states, actions, next_states, steps=30)

    seeds = config.seeds or [42, 123, 2026, 3407, 7777]
    avail = float(config.observation_availability if config.observation_availability is not None else 1.0)
    regime = config.resource_regime or "R0"

    summary: Dict[str, Any] = {}
    for vname, vmode in VARIANTS:
        morts = []
        for seed in seeds:
            cfg = ELIXIRConfig(**config.to_dict())
            cfg.seed = int(seed)
            cfg.resource_regime = regime
            cfg.observation_availability = avail
            cfg.observation_constraints = {
                "enabled": avail < 1.0,
                "availability": avail,
                "mask_mode": "derived",
                "mask_fill": "unknown",
            }
            m = _eval_variant(cfg, vname, vmode, pinn, learned)
            if "error" not in m:
                morts.append(m.get("mortality_rate", 1.0))
        summary[vname] = {
            "mortality_mean": float(np.mean(morts)) if morts else float("nan"),
            "mortality_std": float(np.std(morts, ddof=1)) if len(morts) > 1 else 0.0,
            "n_seeds": len(morts),
        }

    out_dir = ROOT / "results" / "pinn"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now().isoformat(),
        "condition": f"{regime}_obs{avail}",
        "variants": summary,
        "canonical_baseline_rc_safe_ppo": 0.416,
        "canonical_baseline_heuristic": 0.580,
    }
    (out_dir / "main_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    output_dir = experiment_output_dir(config, "elixir_pinn_benchmark")
    save_study_artifacts(output_dir, config, {"summary": summary})
    _write_benchmark_md(summary, payload)
    return {"output_dir": str(output_dir), "summary": summary}


def _write_benchmark_md(summary: Dict, payload: Dict) -> None:
    lines = [
        "# ELIXIR-PINN Main Benchmark",
        "",
        "> Compared against canonical RC-Safe-PPO baseline (41.6% @ R0 full). Simulation-only.",
        "",
        f"**Condition:** {payload['condition']}",
        "",
        "| Variant | Mean mortality | ± SD |",
        "|:--------|---------------:|-----:|",
    ]
    labels = {
        "A_rc_safe_ppo": "A: RC-Safe-PPO",
        "B_learned_dynamics": "B: + learned dynamics",
        "C_pinn_reconstruction": "C: + PINN reconstruction",
        "D_pinn_uncertainty": "D: + uncertainty",
        "E_pinn_shield": "E: + shield",
    }
    for k, block in summary.items():
        lines.append(
            f"| {labels.get(k, k)} | {block['mortality_mean']:.1%} | {block['mortality_std']:.1%} |"
        )
    lines.append("\nRegenerate: `python -m experiments.run_experiment --config config/elixir_pinn/pinn_full.yaml`")
    (ROOT / "docs" / "ELIXIR_PINN_MAIN_BENCHMARK.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    cfg = ELIXIRConfig.from_yaml(str(ROOT / "config/elixir_pinn/pinn_full.yaml"))
    run_elixir_pinn_benchmark(cfg)
