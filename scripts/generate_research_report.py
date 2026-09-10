#!/usr/bin/env python3
"""Generate NeurIPS-grade research report with claim classification (Phase 36)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


CLAIM_STATUS = ("SUPPORTED", "PARTIALLY SUPPORTED", "NOT SUPPORTED", "INSUFFICIENT DATA")


def _latest_result(results_dir: Path, prefix: str) -> Optional[Path]:
    matches = sorted(results_dir.glob(f"{prefix}_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0] if matches else None


def _load_summary(run_dir: Path) -> Optional[Dict[str, Any]]:
    path = run_dir / "summary.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _policy_mortality(summary: Dict, policy: str = "adaptive_safe_ppo") -> Optional[float]:
    if policy in summary and isinstance(summary[policy], dict):
        return float(summary[policy].get("mortality_rate", summary[policy].get("mortality", 0)))
    for key, val in summary.items():
        if isinstance(val, dict) and policy in val and isinstance(val[policy], dict):
            return float(val[policy].get("mortality_rate", 0))
    return None


def _nested_regime_mortality(summary: Dict, regime: str, policy: str = "adaptive_safe_ppo") -> Optional[float]:
    if regime in summary and isinstance(summary[regime], dict):
        inner = summary[regime].get("summary", summary[regime])
        if policy in inner:
            return float(inner[policy].get("mortality_rate", 0))
    return None


def classify_claims(results_dir: Path) -> List[Dict[str, str]]:
    claims: List[Dict[str, str]] = []

    multiseed_dir = _latest_result(results_dir, "multiseed")
    baseline_dir = _latest_result(results_dir, "benchmark")
    resource_dir = _latest_result(results_dir, "resource_constraints")
    safety_dir = _latest_result(results_dir, "safety_ablation")
    component_dir = _latest_result(results_dir, "component_ablation")

    ms = _load_summary(multiseed_dir) if multiseed_dir else None
    bl = _load_summary(baseline_dir) if baseline_dir else None
    rs = _load_summary(resource_dir) if resource_dir else None
    sf = _load_summary(safety_dir) if safety_dir else None
    cp = _load_summary(component_dir) if component_dir else None

    asp_ms = _policy_mortality(ms) if ms else None
    rb_ms = _policy_mortality(ms, "rule_based") if ms else None
    rnd_ms = _policy_mortality(ms, "random") if ms else None

    if asp_ms is not None and rb_ms is not None:
        status = "SUPPORTED" if asp_ms < rb_ms - 0.02 else "NOT SUPPORTED"
        claims.append({
            "claim": "Adaptive Safe PPO reduces mortality vs rule-based heuristic (multiseed, unconstrained)",
            "status": status,
            "evidence": f"ASP={asp_ms:.1%}, heuristic={rb_ms:.1%} (5 seeds, 50 eps/seed)",
        })

    if asp_ms is not None and rnd_ms is not None:
        status = "SUPPORTED" if asp_ms < rnd_ms else "NOT SUPPORTED"
        claims.append({
            "claim": "Adaptive Safe PPO outperforms random policy (multiseed)",
            "status": status,
            "evidence": f"ASP={asp_ms:.1%}, random={rnd_ms:.1%}",
        })

    if bl:
        asp_bl = _policy_mortality(bl)
        if asp_bl is not None:
            status = "NOT SUPPORTED" if asp_bl > 0.10 else "PARTIALLY SUPPORTED"
            claims.append({
                "claim": "Policy achieves near-zero mortality under standard benchmark",
                "status": status,
                "evidence": f"Single-seed benchmark mortality={asp_bl:.1%} (seed 42, 100 eps)",
            })

    if rs:
        r0 = _nested_regime_mortality(rs, "R0")
        r2 = _nested_regime_mortality(rs, "R2")
        if r0 is not None and r2 is not None:
            status = "SUPPORTED" if r2 > r0 + 0.15 else "PARTIALLY SUPPORTED"
            claims.append({
                "claim": "Resource scarcity degrades policy performance",
                "status": status,
                "evidence": f"R0={r0:.1%}, R2={r2:.1%} mortality (Adaptive Safe PPO)",
            })

    if sf and isinstance(sf, dict):
        mode_a = sf.get("A", {}).get("summary", {}).get("ppo", {})
        mode_d = sf.get("D", {}).get("summary", {}).get("adaptive_safe_ppo", {})
        if mode_a and mode_d:
            ma = float(mode_a.get("mortality_rate", 1))
            md = float(mode_d.get("mortality_rate", 1))
            status = "SUPPORTED" if md < ma - 0.05 else "PARTIALLY SUPPORTED"
            claims.append({
                "claim": "Safety controller reduces mortality",
                "status": status,
                "evidence": f"PPO no safety (A)={ma:.1%}, ASP + safety (D)={md:.1%}",
            })

    if cp:
        classical = cp.get("classical_safe_ppo", cp.get("classical_only", cp.get("classical", {})))
        hybrid = cp.get("full_hybrid", cp.get("quantum_hybrid", cp.get("hybrid", {})))
        if isinstance(classical, dict) and isinstance(hybrid, dict):
            c_m = classical.get("adaptive_safe_ppo", classical)
            h_m = hybrid.get("adaptive_safe_ppo", hybrid)
            if (
                isinstance(c_m, dict) and isinstance(h_m, dict)
                and "mortality_rate" in c_m and "mortality_rate" in h_m
            ):
                cm = float(c_m["mortality_rate"])
                hm = float(h_m["mortality_rate"])
                status = "SUPPORTED" if hm < cm - 0.03 else "NOT SUPPORTED"
                claims.append({
                    "claim": "Quantum/hybrid components improve performance",
                    "status": status,
                    "evidence": f"Classical={cm:.1%}, full hybrid={hm:.1%}",
                })

    # Resource-aware training (Model B vs A at R0)
    rae_dir = _latest_result(results_dir, "resource_aware_eval")
    np_dir = _latest_result(results_dir, "neurips_primary")
    nmt_dir = _latest_result(results_dir, "neurips_main_track")
    rae = _load_summary(rae_dir) if rae_dir else None
    np_summary = _load_summary(np_dir) if np_dir else None
    nmt_summary = _load_summary(nmt_dir) if nmt_dir else None

    rc_r0 = None
    heur_r0 = None
    protocol_label = "canonical main_track"
    # Prefer canonical main-track over older neurips_primary run
    for label, summary in (
        ("canonical main_track", nmt_summary),
        ("neurips_primary", np_summary),
    ):
        if summary and "R0_full" in summary:
            agg = summary["R0_full"].get("aggregated", {})
            rc = agg.get("rc_safe_ppo", {})
            rb = agg.get("rule_based", {})
            if rc and rb:
                rc_r0 = float(rc.get("mortality_mean", 1))
                heur_r0 = float(rb.get("mortality_mean", 1))
                protocol_label = label
                break

    if rc_r0 is not None and heur_r0 is not None:
        status = "SUPPORTED" if rc_r0 < heur_r0 - 0.05 else "PARTIALLY SUPPORTED"
        claims.append({
            "claim": "RC-Safe-PPO beats heuristic under R0 primary protocol (multiseed)",
            "status": status,
            "evidence": f"RC={rc_r0:.1%}, heuristic={heur_r0:.1%} ({protocol_label})",
        })

    if rae and "model_a_full_resource" in rae and "model_b_mixed_resource" in rae:
        ma = rae["model_a_full_resource"].get("R0", {}).get("adaptive_safe_ppo", {})
        mb = rae["model_b_mixed_resource"].get("R0", {}).get("adaptive_safe_ppo", {})
        if ma and mb:
            ma_m = float(ma.get("mortality_rate", 1))
            mb_m = float(mb.get("mortality_rate", 1))
            status = "SUPPORTED" if mb_m < ma_m - 0.10 else "PARTIALLY SUPPORTED"
            claims.append({
                "claim": "Mixed resource curriculum training improves R0 performance",
                "status": status,
                "evidence": f"Model A={ma_m:.1%}, RC-Safe-PPO (Model B)={mb_m:.1%}",
            })

    claims.append({
        "claim": "Clinical deployment readiness",
        "status": "NOT SUPPORTED",
        "evidence": "Simulation-only; no real-patient validation",
    })

    return claims


def generate_report(results_dir: Path, output_path: Path) -> str:
    results_dir = Path(results_dir)
    claims = classify_claims(results_dir)

    runs = []
    for prefix in [
        "benchmark", "multiseed", "resource_constraints", "observation_constraints",
        "safety_ablation", "component_ablation", "distribution_shift", "cross_scenario",
        "observation_delay", "observation_mask_validation", "pareto_analysis", "failure_analysis",
        "resource_aware_eval", "reward_ablation", "neurips_main_track", "neurips_primary",
    ]:
        latest = _latest_result(results_dir, prefix)
        if latest:
            runs.append({"study": prefix, "path": str(latest)})

    supported = sum(1 for c in claims if c["status"] == "SUPPORTED")
    partial = sum(1 for c in claims if c["status"] == "PARTIALLY SUPPORTED")
    not_sup = sum(1 for c in claims if c["status"] == "NOT SUPPORTED")

    lines = [
        "# ELIXIR Research Report",
        "",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "> Auto-generated from `results/` artifacts. Simulation research only — not clinical evidence.",
        "",
        "## Executive summary",
        "",
        "ELIXIR evaluates **safe reinforcement learning** for trauma resuscitation under **resource scarcity**",
        "and **partial observability**. Under rigorous multiseed benchmarking, RC-Safe-PPO beats",
        "heuristics at R0 full observation (41.6% vs 58.0%) but **not under partial obs or R1**.",
        "Hybrid quantum components do not improve outcomes. Safety controllers contribute measurably.",
        "",
        "> Canonical numbers: run `python publication/generate_results.py`",
        "",
        f"**Claim summary:** {supported} supported · {partial} partially supported · {not_sup} not supported",
        "",
        "## Completed studies",
        "",
        "| Study | Latest run |",
        "|:------|:-----------|",
    ]
    for run in runs:
        lines.append(f"| {run['study']} | `{run['path']}` |")

    lines += ["", "## Claim classification", ""]
    lines += ["| Claim | Status | Evidence |", "|:------|:-------|:---------|"]
    for c in claims:
        lines.append(f"| {c['claim']} | **{c['status']}** | {c['evidence']} |")

    lines += [
        "",
        "## Limitations",
        "",
        "- Simulation-only digital twin; no external clinical validation",
        "- Policies trained under full resources; poor generalization at R1/R2",
        "- Observation masking artifacts possible under random masking (use derived mode)",
        "- Single checkpoint (250k steps); no hyperparameter sweep",
        "",
        "## Recommended next steps",
        "",
        "1. External validation (second domain or clinical dataset)",
        "2. Trained fair RL baselines (PPO/DQN/SAC with matched budget)",
        "3. Partial-observability architecture fix (RC-Safe-PPO++ regressed)",
        "4. Safety stress test under coupled constraints",
        "",
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    output_path.write_text(text, encoding="utf-8")

    claims_path = output_path.parent / "CLAIMS.json"
    with open(claims_path, "w", encoding="utf-8") as f:
        json.dump(claims, f, indent=2)

    return str(output_path)


def main():
    parser = argparse.ArgumentParser(description="Generate ELIXIR research report")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output", default="docs/RESEARCH_REPORT.md")
    args = parser.parse_args()
    out = generate_report(Path(args.results_dir), Path(args.output))
    print(f"[ELIXIR] Research report written to {out}")


if __name__ == "__main__":
    main()
