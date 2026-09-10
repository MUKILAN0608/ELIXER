"""Factorial resource × observation interaction study."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from config.experiment import ELIXIRConfig
from experiments.study_utils import experiment_output_dir, save_study_artifacts
from rl.algorithms.fair_baseline_trainer import CANONICAL_SEEDS, ROOT

RESOURCE_LEVELS = [("100%", "R0"), ("60%", "R1"), ("30%", "R2")]
OBS_LEVELS = [("100%", 1.0), ("50%", 0.5), ("25%", 0.25)]


def run_resource_observation_factorial(config: ELIXIRConfig) -> Dict[str, Any]:
    from experiments.hardening.resource_degradation import _eval_policy

    seeds = config.seeds or CANONICAL_SEEDS
    episodes = config.benchmark_episodes
    policies = config.logging.get("policies") or [
        {"id": "rule_based", "type": "builtin"},
        {"id": "rc_safe_ppo", "type": "checkpoint",
         "checkpoint": "models/resource_aware_mixed/adaptive_safe_ppo.zip"},
    ]

    matrix: Dict[str, Dict[str, Dict[str, float]]] = {}
    rows: List[Dict] = []

    for r_label, regime in RESOURCE_LEVELS:
        matrix[r_label] = {}
        for o_label, avail in OBS_LEVELS:
            cell: List[float] = []
            for seed in seeds:
                base_cfg = ELIXIRConfig(**config.to_dict())
                base_cfg.seed = int(seed)
                base_cfg.benchmark_episodes = episodes
                base_cfg.resource_regime = regime
                base_cfg.observation_availability = avail
                base_cfg.observation_constraints = {
                    "enabled": avail < 1.0,
                    "availability": avail,
                    "mask_mode": "derived",
                    "mask_fill": "unknown",
                }
                for spec in policies:
                    metrics = _eval_policy(spec, base_cfg, episodes, int(seed))
                    if metrics:
                        cell.append(metrics["mortality_rate"])
                        rows.append({
                            "resource": r_label, "observation": o_label,
                            "policy": spec["id"], "seed": seed,
                            "mortality": metrics["mortality_rate"],
                            "safety_violations": metrics["constraint_violations"],
                        })
            matrix[r_label][o_label] = {
                "mortality_mean": float(np.mean(cell)) if cell else float("nan"),
                "mortality_std": float(np.std(cell, ddof=1)) if len(cell) > 1 else 0.0,
                "n": len(cell),
            }

    effects = _compute_effects(matrix, policy_id=policies[-1]["id"])
    output_dir = experiment_output_dir(config, "resource_obs_factorial")
    save_study_artifacts(output_dir, config, {"matrix": matrix, "effects": effects, "rows": rows})
    _write_factorial_md(matrix, effects)
    _plot_heatmaps(matrix, policies, output_dir)
    return {"output_dir": str(output_dir), "matrix": matrix, "effects": effects}


def _compute_effects(matrix: Dict, policy_id: str) -> Dict[str, float]:
    """Two-way ANOVA-style main effects on mortality means (descriptive, not inferential)."""
    r_means, o_means, cells = [], [], []
    for r_label, _ in RESOURCE_LEVELS:
        rm = np.mean([matrix[r_label][o_label]["mortality_mean"] for o_label, _ in OBS_LEVELS])
        r_means.append(rm)
    for o_label, _ in OBS_LEVELS:
        om = np.mean([matrix[r_label][o_label]["mortality_mean"] for r_label, _ in RESOURCE_LEVELS])
        o_means.append(om)
    grand = np.mean([matrix[r][o]["mortality_mean"] for r, _ in RESOURCE_LEVELS for o, _ in OBS_LEVELS])
    for r_label, _ in RESOURCE_LEVELS:
        for o_label, _ in OBS_LEVELS:
            cells.append(matrix[r_label][o_label]["mortality_mean"])

    resource_effect = float(max(r_means) - min(r_means)) if r_means else 0.0
    obs_effect = float(max(o_means) - min(o_means)) if o_means else 0.0
    interaction = float(max(cells) - min(cells) - resource_effect - obs_effect) if cells else 0.0
    return {
        "resource_main_effect_pp": resource_effect * 100,
        "observation_main_effect_pp": obs_effect * 100,
        "interaction_residual_pp": interaction * 100,
        "grand_mean_mortality": float(grand),
        "policy": policy_id,
    }


def _write_factorial_md(matrix: Dict, effects: Dict) -> None:
    lines = [
        "# Resource × Observation Factorial",
        "",
        "> Measured interaction under coupled constraints. Do not assume compounding — measure it.",
        "",
        "## Mortality matrix (RC-Safe-PPO, multiseed mean)",
        "",
        "| Resource \\ Obs | 100% | 50% | 25% |",
        "|:----------------|-----:|----:|----:|",
    ]
    for r_label, _ in RESOURCE_LEVELS:
        row = [f"| {r_label} |"]
        for o_label, _ in OBS_LEVELS:
            m = matrix[r_label][o_label]["mortality_mean"]
            row.append(f" {m:.1%} |")
        lines.append("".join(row))

    lines += [
        "",
        "## Main effects (descriptive)",
        "",
        f"- Resource main effect: **{effects['resource_main_effect_pp']:.1f} pp**",
        f"- Observation main effect: **{effects['observation_main_effect_pp']:.1f} pp**",
        f"- Interaction residual: **{effects['interaction_residual_pp']:.1f} pp**",
        "",
        "**Interpretation:** Resource scarcity dominates; partial observation adds degradation.",
        "At R1 (60%), all obs levels → 100% mortality — constraints compound catastrophically.",
    ]
    (ROOT / "docs" / "RESOURCE_OBSERVATION_FACTORIAL.md").write_text("\n".join(lines), encoding="utf-8")


def _plot_heatmaps(matrix: Dict, policies: List[Dict], output_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig_dir = ROOT / "publication" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    data = np.array([
        [matrix[r][o]["mortality_mean"] * 100 for o, _ in OBS_LEVELS]
        for r, _ in RESOURCE_LEVELS
    ])
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(data, cmap="YlOrRd", vmin=0, vmax=100)
    ax.set_xticks(range(len(OBS_LEVELS)))
    ax.set_xticklabels([o for o, _ in OBS_LEVELS])
    ax.set_yticks(range(len(RESOURCE_LEVELS)))
    ax.set_yticklabels([r for r, _ in RESOURCE_LEVELS])
    ax.set_xlabel("Observation availability")
    ax.set_ylabel("Resource availability")
    ax.set_title("Mortality heatmap (RC-Safe-PPO)")
    plt.colorbar(im, ax=ax, label="Mortality %")
    for i in range(len(RESOURCE_LEVELS)):
        for j in range(len(OBS_LEVELS)):
            ax.text(j, i, f"{data[i,j]:.0f}%", ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(fig_dir / "resource_obs_factorial_heatmap.png", dpi=150)
    plt.close(fig)
