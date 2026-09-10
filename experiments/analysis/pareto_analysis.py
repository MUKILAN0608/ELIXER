"""Resource-performance Pareto analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt

from config.experiment import ELIXIRConfig
from experiments.study_utils import experiment_output_dir, run_benchmark_for_config, save_study_artifacts


def run_pareto_analysis(config: ELIXIRConfig) -> Dict[str, Any]:
    regimes = config.logging.get("regimes") or ["R0", "R80", "R1", "R40", "R2", "R20"]
    regime_pct = {"R0": 100, "R80": 80, "R60": 60, "R1": 60, "R40": 40, "R20": 20, "R2": 30}

    points: List[Dict[str, Any]] = []
    for regime in regimes:
        cfg = ELIXIRConfig(**config.to_dict())
        cfg.resource_regime = regime
        results = run_benchmark_for_config(cfg, policies=["adaptive_safe_ppo", "rule_based"])
        pct = regime_pct.get(regime, 100)
        for policy, res in results.items():
            m = res.metrics
            points.append({
                "regime": regime,
                "resource_pct": pct,
                "policy": policy,
                "mortality_rate": m["mortality_rate"],
                "survival_time": m["survival_time"],
                "blood_usage": m["blood_usage"],
            })

    output_dir = experiment_output_dir(config, "pareto_analysis")
    save_study_artifacts(output_dir, config, {"points": points})
    _plot(output_dir / "figures", points)
    return {"output_dir": str(output_dir), "points": points}


def _plot(fig_dir: Path, points: List[Dict]) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    asp = sorted([p for p in points if p["policy"] == "adaptive_safe_ppo"], key=lambda p: -p["resource_pct"])
    if not asp:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([p["resource_pct"] for p in asp], [p["mortality_rate"] for p in asp], "o-", color="#c0392b")
    ax.set_xlabel("Resource availability (%)")
    ax.set_ylabel("Mortality rate")
    ax.set_title("Resource scarcity vs Mortality (Adaptive Safe PPO)")
    ax.invert_xaxis()
    fig.tight_layout()
    fig.savefig(fig_dir / "resource_pareto.pdf")
    plt.close(fig)
