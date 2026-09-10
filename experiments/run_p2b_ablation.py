#!/usr/bin/env python3
"""Phase 12 — Ablation ladder summary (A-H).

Aggregates dynamics quality (constraint_metrics.json) and multi-step results
(multistep_dynamics.json) into a single ablation table. Variant A has no
dynamics model (RC-Safe-PPO only) and is reported as the reference row.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.p2b_common import RESULTS, save_json, append_registry


def _load(name):
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cm = _load("constraint_metrics.json").get("variants", {})
    ms = _load("multistep_dynamics.json").get("variants", {})

    ladder = {}
    for v in ["A", "B", "C", "D", "E", "F", "G", "H"]:
        row = {"has_dynamics": v != "A"}
        if v in cm:
            row["one_step_rmse"] = cm[v]["test"].get("rmse")
            row["PCE"] = cm[v]["test"].get("pce")
            row["PhCE"] = cm[v]["test"].get("phce")
            row["BCE"] = cm[v]["test"].get("bce")
            row["parameters"] = cm[v].get("parameters")
            row["inference_latency_ms"] = cm[v].get("inference_latency_ms")
        if v in ms:
            row["multistep"] = {h: ms[v][h].get("rmse") for h in ms[v]}
        ladder[v] = row

    save_json("ablations/ablation_ladder.json", {
        "timestamp": datetime.now().isoformat(), "seed": args.seed, "ladder": ladder,
    })
    append_registry({"experiment": "p2b_ablation", "seed": args.seed, "timestamp": datetime.now().isoformat()})
    print("[P2B] Wrote results/p2b/ablations/ablation_ladder.json")
    for v, row in ladder.items():
        print(f"  {v}: rmse={row.get('one_step_rmse')} params={row.get('parameters')}")


if __name__ == "__main__":
    main()
