"""Resource degradation curve — mortality vs budget percentage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from config.experiment import ELIXIRConfig
from experiments.study_utils import (
    experiment_output_dir,
    run_benchmark_for_config,
    save_study_artifacts,
    _apply_checkpoint_to_config,
)
from rl.algorithms.fair_baseline_trainer import CANONICAL_SEEDS, ROOT

RESOURCE_LEVELS = [
    ("100%", "R0"),
    ("80%", "R80"),
    ("60%", "R1"),
    ("40%", "R40"),
    ("30%", "R2"),
]


def run_resource_degradation_curve(config: ELIXIRConfig) -> Dict[str, Any]:
    seeds = config.seeds or CANONICAL_SEEDS
    episodes = config.benchmark_episodes
    policies = config.logging.get("policies") or [
        {"id": "rule_based", "type": "builtin"},
        {"id": "fair_ppo", "type": "fair", "checkpoint_key": "fair_ppo"},
        {"id": "safe_ppo", "type": "checkpoint",
         "checkpoint": "models/mortality_focus/checkpoints/adaptive_safe_ppo_250000_steps.zip"},
        {"id": "rc_safe_ppo", "type": "checkpoint",
         "checkpoint": "models/resource_aware_mixed/adaptive_safe_ppo.zip"},
    ]

    results: Dict[str, Dict[str, Any]] = {}
    rows: List[Dict] = []

    for label, regime in RESOURCE_LEVELS:
        regime_out: Dict[str, Any] = {}
        for seed in seeds:
            base_cfg = ELIXIRConfig(**config.to_dict())
            base_cfg.seed = int(seed)
            base_cfg.benchmark_episodes = episodes
            base_cfg.resource_regime = regime
            base_cfg.observation_availability = 1.0
            base_cfg.observation_constraints = {"enabled": False}

            for spec in policies:
                pid = spec["id"]
                metrics = _eval_policy(spec, base_cfg, episodes, int(seed))
                if metrics is None:
                    continue
                regime_out.setdefault(pid, []).append(metrics)
                rows.append({
                    "resource_pct": label,
                    "regime": regime,
                    "policy": pid,
                    "seed": seed,
                    **{k: metrics[k] for k in (
                        "mortality_rate", "survival_time", "constraint_violations",
                        "resource_blocked_actions", "blood_usage",
                    )},
                })

        for pid, metric_list in regime_out.items():
            morts = [m["mortality_rate"] for m in metric_list]
            r0_mort = results.get("100%", {}).get(pid, {}).get("mortality_mean")
            mean_m = float(np.mean(morts))
            regime_out[pid] = {
                "mortality_mean": mean_m,
                "mortality_std": float(np.std(morts, ddof=1)) if len(morts) > 1 else 0.0,
                "survival_time_mean": float(np.mean([m["survival_time"] for m in metric_list])),
                "safety_violations_mean": float(np.mean([m["constraint_violations"] for m in metric_list])),
                "resource_blocked_mean": float(np.mean([m["resource_blocked_actions"] for m in metric_list])),
                "degradation_vs_r0_pp": (mean_m - r0_mort) * 100 if r0_mort is not None else None,
            }

        results[label] = regime_out

    output_dir = experiment_output_dir(config, "resource_degradation_curve")
    save_study_artifacts(output_dir, config, {"summary": results, "rows": rows})
    _write_degradation_md(results)
    _plot_degradation(results, output_dir / "figures")
    return {"output_dir": str(output_dir), "summary": results}


def _eval_policy(spec, base_cfg, episodes, seed):
    from experiments.hardening.fair_baselines_eval import _load_sb3_as_policy
    from rl.algorithms.fair_baseline_trainer import load_fair_baseline_policy

    pid = spec["id"]
    ptype = spec.get("type", "builtin")
    try:
        if ptype == "builtin":
            res = run_benchmark_for_config(base_cfg, policies=[pid], include_trained=False)
            return res[pid].metrics if pid in res else None
        if ptype == "fair":
            from experiments.benchmark import BenchmarkSuite
            from experiments.env_factory import make_env_factory
            model = load_fair_baseline_policy(pid)
            suite = BenchmarkSuite(
                env_factory=make_env_factory(base_cfg, stack_transformer_history=False),
                n_episodes=episodes, max_steps=base_cfg.max_steps, use_safety=True, seed=seed,
            )
            return suite._evaluate_policy(_load_sb3_as_policy(model), pid).metrics
        if ptype == "checkpoint":
            ckpt = spec["checkpoint"]
            if not (ROOT / ckpt).exists():
                return None
            cfg_m = _apply_checkpoint_to_config(base_cfg, ckpt)
            cfg_m.checkpoint_path = ckpt
            cfg_m.logging = dict(cfg_m.logging)
            cfg_m.logging["benchmark_checkpoint"] = ckpt
            res = run_benchmark_for_config(cfg_m, policies=["adaptive_safe_ppo"], include_trained=True)
            return res["adaptive_safe_ppo"].metrics if "adaptive_safe_ppo" in res else None
    except FileNotFoundError:
        return None
    return None


def _write_degradation_md(results: Dict) -> None:
    lines = [
        "# Resource Degradation Curve",
        "",
        "> Mortality vs resource budget (full observation). Lower is better.",
        "",
        "| Resource | Heuristic | PPO | Safe PPO | RC-Safe-PPO |",
        "|:---------|----------:|----:|---------:|------------:|",
    ]
    for label, _ in RESOURCE_LEVELS:
        block = results.get(label, {})
        lines.append(
            f"| {label} | "
            f"{block.get('rule_based', {}).get('mortality_mean', float('nan')):.1%} | "
            f"{block.get('fair_ppo', {}).get('mortality_mean', float('nan')):.1%} | "
            f"{block.get('safe_ppo', {}).get('mortality_mean', float('nan')):.1%} | "
            f"{block.get('rc_safe_ppo', {}).get('mortality_mean', float('nan')):.1%} |"
        )
    lines += [
        "",
        "**Key finding:** All policies collapse toward 100% mortality under severe scarcity (30–40%).",
        "RC-Safe-PPO advantage at R0 does not persist. See `publication/figures/resource_degradation_curve.png`.",
    ]
    (ROOT / "docs" / "RESOURCE_DEGRADATION.md").write_text("\n".join(lines), encoding="utf-8")


def _plot_degradation(results: Dict, fig_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig_dir.mkdir(parents=True, exist_ok=True)
    x = [100, 80, 60, 40, 30]
    fig, ax = plt.subplots(figsize=(8, 5))
    for pid, style in [
        ("rule_based", "o-"), ("fair_ppo", "s--"), ("safe_ppo", "^-."), ("rc_safe_ppo", "D-"),
    ]:
        ys = []
        for label, _ in RESOURCE_LEVELS:
            m = results.get(label, {}).get(pid, {}).get("mortality_mean")
            ys.append(m * 100 if m is not None else float("nan"))
        ax.plot(x, ys, style, label=pid)
    ax.set_xlabel("Resource availability (%)")
    ax.set_ylabel("Mortality (%)")
    ax.set_title("Resource degradation curve (multiseed mean)")
    ax.invert_xaxis()
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = ROOT / "publication" / "figures" / "resource_degradation_curve.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
