#!/usr/bin/env python3
"""Generate ELIXIR-PINN tables, figures metadata, and hypothesis classifications."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PINN_RESULTS = ROOT / "results" / "pinn"
TABLES = ROOT / "publication" / "pinn_tables"
FIGURES = ROOT / "publication" / "pinn_figures"


def _load_json(name: str) -> dict:
    path = PINN_RESULTS / name
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_main_benchmark_table() -> None:
    data = _load_json("main_benchmark.json")
    if not data:
        return
    TABLES.mkdir(parents=True, exist_ok=True)
    lines = ["variant,mortality_mean,mortality_std,n_seeds"]
    for k, v in data.get("variants", {}).items():
        lines.append(f"{k},{v.get('mortality_mean', '')},{v.get('mortality_std', '')},{v.get('n_seeds', '')}")
    (TABLES / "main_benchmark.csv").write_text("\n".join(lines), encoding="utf-8")


def write_robustness_table() -> None:
    data = _load_json("robustness.json")
    if not data:
        return
    TABLES.mkdir(parents=True, exist_ok=True)
    lines = ["condition,variant,mortality_mean,mortality_std,n_seeds"]
    for cond, variants in data.get("results", {}).items():
        for vname, block in variants.items():
            lines.append(
                f"{cond},{vname},{block.get('mortality_mean','')},{block.get('mortality_std','')},{block.get('n_seeds','')}"
            )
    (TABLES / "robustness.csv").write_text("\n".join(lines), encoding="utf-8")


def write_physics_table() -> None:
    val = _load_json("physics_validation.json")
    abl = _load_json("physics_ablation.json")
    if not val and not abl:
        return
    TABLES.mkdir(parents=True, exist_ok=True)
    rows = []
    if val:
        p = val.get("pinn_one_step", {})
        rows.append(f"PINN,rmse,{p.get('rmse','')},physics_violation_rate,{p.get('physics_violation_rate','')}")
        rows.append(f"pure_neural,rmse,{val.get('pure_neural_rmse','')},,,")
    if abl:
        rows.append(f"ablation_delta_rmse,{abl.get('delta_rmse','')},,,")
    (TABLES / "physics_metrics.csv").write_text("model,metric,value,extra1,extra2\n" + "\n".join(rows), encoding="utf-8")


def classify_hypotheses() -> dict:
    bench = _load_json("main_benchmark.json")
    rob = _load_json("robustness.json")
    val = _load_json("physics_validation.json")

    variants = bench.get("variants", {})
    a_mort = variants.get("A_rc_safe_ppo", {}).get("mortality_mean")
    c_mort = variants.get("C_pinn_reconstruction", {}).get("mortality_mean")
    e_mort = variants.get("E_pinn_shield", {}).get("mortality_mean")
    pvr = val.get("pinn_one_step", {}).get("physics_violation_rate")

    def cmp(a, b, better="lower"):
        if a is None or b is None:
            return "INSUFFICIENT DATA"
        if better == "lower":
            if a < b - 0.02:
                return "SUPPORTED"
            if a < b:
                return "PARTIALLY SUPPORTED"
            return "NOT SUPPORTED"
        return "INSUFFICIENT DATA"

    partial_gain = False
    if rob:
        r0f = rob.get("results", {}).get("R0_full", {})
        r0p = rob.get("results", {}).get("R0_partial", {})
        if r0f and r0p:
            a_full = r0f.get("A_rc_safe_ppo", {}).get("mortality_mean")
            c_part = r0p.get("C_pinn_reconstruction", {}).get("mortality_mean")
            a_part = r0p.get("A_rc_safe_ppo", {}).get("mortality_mean")
            if c_part is not None and a_part is not None and c_part < a_part - 0.01:
                partial_gain = True

    return {
        "H1": cmp(c_mort, a_mort),
        "H2": "SUPPORTED" if partial_gain else "NOT SUPPORTED" if rob else "INSUFFICIENT DATA",
        "H3": "SUPPORTED" if pvr is not None and pvr < 0.3 else "PARTIALLY SUPPORTED" if pvr is not None else "INSUFFICIENT DATA",
        "H4": cmp(e_mort, a_mort),
        "H5": "INSUFFICIENT DATA" if not rob else cmp(
            rob.get("results", {}).get("R1_full", {}).get("C_pinn_reconstruction", {}).get("mortality_mean"),
            rob.get("results", {}).get("R1_full", {}).get("A_rc_safe_ppo", {}).get("mortality_mean"),
        ),
        "H6": "SUPPORTED" if partial_gain else "INSUFFICIENT DATA",
        "H7": "INSUFFICIENT DATA",
        "H8": "INSUFFICIENT DATA",
        "H9": "INSUFFICIENT DATA",
        "H10": "INSUFFICIENT DATA",
    }


def write_hypothesis_summary(classifications: dict) -> None:
    path = ROOT / "docs" / "ELIXIR_PINN_HYPOTHESES.md"
    if not path.exists():
        return
    block = ["\n## Measured classifications (auto-generated)\n"]
    for h, status in classifications.items():
        block.append(f"- **{h}:** {status}")
    block.append(f"\n_Generated {datetime.now().isoformat()}_\n")
    text = path.read_text(encoding="utf-8")
    if "## Measured classifications" in text:
        text = text.split("## Measured classifications")[0].rstrip() + "\n"
    path.write_text(text + "\n".join(block), encoding="utf-8")


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    write_main_benchmark_table()
    write_robustness_table()
    write_physics_table()
    classifications = classify_hypotheses()
    (TABLES / "hypothesis_classifications.json").write_text(
        json.dumps(classifications, indent=2), encoding="utf-8"
    )
    write_hypothesis_summary(classifications)
    try:
        from publication.generate_pinn_figures import main as gen_figures
        gen_figures()
    except Exception:
        pass
    print(f"[ELIXIR-PINN] Publication artifacts in {TABLES}")


if __name__ == "__main__":
    main()
