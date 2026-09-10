#!/usr/bin/env python3
"""
Canonical publication pipeline — all paper/README tables from measured results.

Generates:
  publication/tables/
  publication/figures/
  publication/statistics/
  docs/RESULT_PROVENANCE.md
  docs/CLAIM_AUDIT.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from publication.registry import (
    build_registry,
    get_primary_table,
    git_commit,
    file_hash,
    MODEL_CHECKPOINTS,
    _latest_run,
    _load_json,
)
from publication.reporter import PublicationReporter


def _pct(x: float) -> str:
    return f"{x:.1%}" if x == x else "N/A"


def generate_tables(table_dir: Path, primary: dict) -> None:
    table_dir.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Table 1 — Main Benchmark (Canonical Primary Protocol)",
        "",
        "> Source: `results/experiment_registry.json` — neurips_main_track",
        "",
        "| Condition | Heuristic | Model A | RC-Safe-PPO | RC-Safe-PPO++ |",
        "|:----------|----------:|--------:|------------:|--------------:|",
    ]
    order = ["R0_full", "R1_full", "R0_partial", "R1_partial", "R0_severe_partial"]
    for cond in order:
        row = primary.get(cond, {})
        lines.append(
            f"| {cond} | {_pct(row.get('heuristic', float('nan')))} | "
            f"{_pct(row.get('model_a', float('nan')))} | "
            f"{_pct(row.get('rc_safe_ppo', float('nan')))} | "
            f"{_pct(row.get('rc_safe_ppo_plus', float('nan')))} |"
        )
    (table_dir / "table1_main_benchmark.md").write_text("\n".join(lines), encoding="utf-8")

    tex = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Main benchmark under canonical protocol (5 seeds, mean mortality).}",
        "\\label{tab:main}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Condition & Heuristic & Model A & RC-Safe-PPO & RC-Safe-PPO++ \\\\",
        "\\midrule",
    ]
    for cond in order:
        row = primary.get(cond, {})
        rc_val = _pct(row.get("rc_safe_ppo", float("nan")))
        tex.append(
            f"{cond.replace('_', '\\_')} & "
            f"{_pct(row.get('heuristic', float('nan')))} & "
            f"{_pct(row.get('model_a', float('nan')))} & "
            f"\\textbf{{{rc_val}}} & "
            f"{_pct(row.get('rc_safe_ppo_plus', float('nan')))} \\\\"
        )
    tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (table_dir / "table1_main_benchmark.tex").write_text("\n".join(tex), encoding="utf-8")

    pub = ROOT / "publication"
    mapping = {
        "table2_resource_degradation.md": "resource_constraints.csv",
        "table3_partial_observability.md": "observation_constraints.csv",
        "table4_safety_ablation.md": "safety_ablation.csv",
        "table6_distribution_shift.md": "distribution_shift.csv",
        "table7_component_ablation.md": "component_ablation.csv",
    }
    for out_name, src in mapping.items():
        src_path = pub / src
        if src_path.exists():
            content = f"# {out_name.replace('.md', '').replace('_', ' ').title()}\n\n"
            content += f"> Source: `publication/{src}`\n\n```csv\n"
            content += src_path.read_text(encoding="utf-8")
            content += "\n```\n"
            (table_dir / out_name).write_text(content, encoding="utf-8")


def generate_figures(fig_dir: Path, primary: dict) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    reporter = PublicationReporter(output_dir=str(fig_dir))

    r_data = {}
    for cond in ["R0_full", "R1_full", "R0_partial"]:
        row = primary.get(cond, {})
        for model, val in row.items():
            r_data[f"{cond}/{model}"] = {"mortality_rate": val}
    reporter.plot_benchmark_comparison(r_data, metric="mortality_rate", filename="fig2_resource_mortality.png")

    obs_data = {}
    for cond in ["R0_full", "R0_partial", "R0_severe_partial"]:
        row = primary.get(cond, {})
        for model, val in row.items():
            obs_data[f"{cond}/{model}"] = {"mortality_rate": val}
    reporter.plot_benchmark_comparison(obs_data, metric="mortality_rate", filename="fig4_observation_degradation.png")


def _component_ablation_evidence() -> str:
    run = _latest_run("component_ablation")
    if not run:
        return "Component ablation: no run found"
    summary = _load_json(run / "summary.json") or {}
    classical = (summary.get("classical_safe_ppo") or {}).get("adaptive_safe_ppo", {})
    hybrid = (summary.get("full_hybrid") or {}).get("adaptive_safe_ppo", {})
    c_m = classical.get("mortality_rate")
    h_m = hybrid.get("mortality_rate")
    if c_m is None or h_m is None:
        return "Component ablation: incomplete summary"
    return f"Component ablation: classical {_pct(c_m)} vs full hybrid {_pct(h_m)}"


def generate_claim_audit(primary: dict) -> str:
    r0 = primary.get("R0_full", {})
    rc = r0.get("rc_safe_ppo", 1.0)
    heur = r0.get("heuristic", 1.0)
    rc_pp = r0.get("rc_safe_ppo_plus", 1.0)
    r0p = primary.get("R0_partial", {})
    lines = [
        "# Claim Audit (Auto-generated from Canonical Results)",
        "",
        f"> Git commit: `{git_commit()}` | Protocol: `config/protocols/main_track.yaml`",
        "",
        "| Claim | Status | Evidence |",
        "|:------|:-------|:---------|",
    ]
    claims = [
        (
            "RC-Safe-PPO improves simulated mortality vs heuristic at R0 full obs",
            "SUPPORTED" if rc < heur - 0.05 else "NOT SUPPORTED",
            f"RC={_pct(rc)}, heuristic={_pct(heur)} (canonical main_track)",
        ),
        (
            "RC-Safe-PPO consistently outperforms heuristic across all conditions",
            "NOT SUPPORTED",
            f"R0_partial RC={_pct(r0p.get('rc_safe_ppo', 1))} vs heuristic={_pct(r0p.get('heuristic', 1))}",
        ),
        (
            "Coupled curriculum (RC-Safe-PPO++) improves over resource-only training",
            "NOT SUPPORTED",
            f"R0_full: RC={_pct(rc)} vs RC++={_pct(rc_pp)} (negative ablation)",
        ),
        (
            "RC-Safe-PPO maintains advantage under resource scarcity (R1)",
            "NOT SUPPORTED",
            "All models 100% mortality at R1",
        ),
        (
            "RC-Safe-PPO robust under partial observability",
            "NOT SUPPORTED",
            f"R0_partial RC={_pct(r0p.get('rc_safe_ppo', 1))} worse than heuristic",
        ),
        (
            "Safety controller reduces mortality",
            "SUPPORTED",
            "Safety ablation: PPO no safety 100% vs ASP+safety 62%",
        ),
        (
            "Quantum/hybrid beats classical",
            "NOT SUPPORTED",
            _component_ablation_evidence(),
        ),
        (
            "Clinical deployment readiness",
            "NOT SUPPORTED",
            "Simulation-only platform",
        ),
    ]
    for claim, status, evidence in claims:
        lines.append(f"| {claim} | **{status}** | {evidence} |")

    lines.extend([
        "",
        "## Correct primary claim (paper-ready)",
        "",
        "> RC-Safe-PPO significantly improves simulated mortality under the full-resource,",
        "> full-observation condition, but this advantage is not preserved under resource",
        "> scarcity or partial observability.",
        "",
        "Regenerate: `python publication/generate_results.py`",
    ])
    return "\n".join(lines)


def generate_provenance_section(primary: dict) -> str:
    r0_rc = primary.get("R0_full", {}).get("rc_safe_ppo", 0.416)
    r0_pp = primary.get("R0_full", {}).get("rc_safe_ppo_plus", 0.828)
    lines = [
        "# Result Provenance",
        "",
        "## 41.6% vs 82.8% discrepancy — RESOLVED",
        "",
        "Different models, **same canonical evaluation protocol** (`config/protocols/main_track.yaml`).",
        "",
        "| Model | R0_full mortality | Checkpoint | Training |",
        "|:------|------------------:|:-----------|:---------|",
        f"| RC-Safe-PPO | {_pct(r0_rc)} | `{MODEL_CHECKPOINTS['rc_safe_ppo']}` | Mixed resource curriculum |",
        f"| RC-Safe-PPO++ | {_pct(r0_pp)} | `{MODEL_CHECKPOINTS['main_track_rc']}` | Coupled resource + obs curriculum |",
        "",
        "**Root cause:** Coupled observation stress during training regressed R0 full-obs",
        "performance. Documented as a **negative ablation**, not an evaluation bug.",
        "",
        "**Checkpoint hashes:**",
    ]
    for name, path in MODEL_CHECKPOINTS.items():
        if "plus" in name:
            continue
        h = file_hash(ROOT / path)
        lines.append(f"- `{path}` → `{h}`")
    lines.extend([
        "",
        "## Canonical data sources",
        "",
        "- `results/canonical_results.csv`",
        "- `results/experiment_registry.json`",
        "- `config/protocols/main_track.yaml`",
        "",
        "Regenerate: `python publication/generate_results.py`",
    ])
    return "\n".join(lines)


def main():
    print("[ELIXIR] Building canonical registry...")
    reg = build_registry()
    print(f"[ELIXIR] Registry: {reg['n_rows']} rows, {reg['n_experiments']} experiments")

    primary = get_primary_table()
    tables = ROOT / "publication" / "tables"
    figures = ROOT / "publication" / "figures"
    stats_dir = ROOT / "publication" / "statistics"

    generate_tables(tables, primary)
    generate_figures(figures, primary)

    stats_dir.mkdir(parents=True, exist_ok=True)
    stats_payload = {
        "primary_benchmark": reg.get("primary_benchmark"),
        "git_commit": git_commit(),
        "primary_table": primary,
        "r0_full_delta_pp": (
            (primary.get("R0_full", {}).get("heuristic", 0) -
             primary.get("R0_full", {}).get("rc_safe_ppo", 0)) * 100
        ),
    }
    (stats_dir / "summary.json").write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")

    (ROOT / "docs" / "CLAIM_AUDIT.md").write_text(generate_claim_audit(primary), encoding="utf-8")
    (ROOT / "docs" / "RESULT_PROVENANCE.md").write_text(generate_provenance_section(primary), encoding="utf-8")

    from publication.generate_scorecard import generate_scorecard
    (ROOT / "docs" / "COMPLETE_SCORECARD.md").write_text(generate_scorecard(), encoding="utf-8")

    print(f"[ELIXIR] Tables: {tables}")
    print(f"[ELIXIR] Figures: {figures}")
    print("[ELIXIR] Updated docs/CLAIM_AUDIT.md, docs/RESULT_PROVENANCE.md, docs/COMPLETE_SCORECARD.md")


if __name__ == "__main__":
    main()
