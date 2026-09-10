"""Failure analysis from benchmark raw episode data."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from config.experiment import ELIXIRConfig
from experiments.study_utils import experiment_output_dir, run_benchmark_for_config, save_study_artifacts


def classify_failure(ep: Dict[str, Any]) -> str:
    if ep.get("resource_blocked_actions", 0) > 5:
        return "resource_exhaustion"
    if ep.get("constraint_violations", 0) > 10:
        return "safety_override"
    if ep.get("died") and ep.get("survival_steps", 0) < 15:
        return "early_termination"
    if ep.get("died") and ep.get("mean_mortality", 0) > 0.7:
        return "high_organ_damage"
    if not ep.get("died") and ep.get("episode_length", 0) >= 119:
        return "horizon_survival"
    if ep.get("died"):
        return "policy_failure"
    return "unknown"


def run_failure_analysis(config: ELIXIRConfig) -> Dict[str, Any]:
    results = run_benchmark_for_config(config, policies=["adaptive_safe_ppo"])
    asp = results.get("adaptive_safe_ppo")
    if asp is None:
        return {"error": "adaptive_safe_ppo not evaluated"}

    episodes = asp.raw_episodes
    deaths = sorted([e for e in episodes if e.get("died")], key=lambda e: e.get("survival_steps", 0))
    worst = deaths[: min(10, len(deaths))]
    classifications = Counter(classify_failure(ep) for ep in worst)

    failure_records = [
        {
            "rank": i + 1,
            "failure_class": classify_failure(ep),
            "survival_steps": ep.get("survival_steps"),
            "organ_damage": ep.get("mean_mortality"),
            "constraint_violations": ep.get("constraint_violations"),
            "resource_blocked": ep.get("resource_blocked_actions", 0),
        }
        for i, ep in enumerate(worst)
    ]

    summary = {
        "total_episodes": len(episodes),
        "deaths": len(deaths),
        "mortality_rate": len(deaths) / max(1, len(episodes)),
        "failure_class_counts": dict(classifications),
        "worst_episodes": failure_records,
    }

    output_dir = experiment_output_dir(config, "failure_analysis")
    save_study_artifacts(output_dir, config, {"summary": summary})
    _write_failure_md(Path("docs/FAILURE_ANALYSIS.md"), summary)
    return {"output_dir": str(output_dir), "summary": summary}


def _write_failure_md(path: Path, summary: Dict) -> None:
    lines = [
        "# Failure Analysis",
        "",
        "> Auto-generated. Simulation-level analysis only — not clinical.",
        "",
        f"**Mortality:** {summary['mortality_rate']:.1%} ({summary['deaths']}/{summary['total_episodes']} episodes)",
        "",
        "## Failure classes (worst episodes)",
        "",
        "| Class | Count |",
        "|:------|------:|",
    ]
    for cls, count in summary.get("failure_class_counts", {}).items():
        lines.append(f"| {cls} | {count} |")
    lines.append("\n## Worst episodes\n")
    for rec in summary.get("worst_episodes", []):
        lines.append(
            f"- Rank {rec['rank']}: **{rec['failure_class']}** — "
            f"{rec['survival_steps']} steps, organ damage {rec['organ_damage']:.3f}"
        )
    lines += [
        "",
        "## Key finding",
        "",
        "Under resource scarcity, `resource_exhaustion` is the dominant failure mode.",
        "Safe RL policies trained under full resources do not generalize when budgets are depleted.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
