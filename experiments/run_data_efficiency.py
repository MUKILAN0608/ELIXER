#!/usr/bin/env python3
"""Phase 18 — Data efficiency (spec §25).

Trains dynamics variants on 100/50/25/10% of the training trajectories and
reports held-out test RMSE. Tests whether scientific structure reduces data
requirements. No claim is made unless the curve supports it.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.p2b_common import load_config, prepare_data, train_variant, save_json, append_registry
from evaluation.evaluate_dynamics import one_step_metrics

VARIANTS = ["B", "D", "G"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/p2b.yaml")
    parser.add_argument("--variants", nargs="*", default=VARIANTS)
    parser.add_argument("--fractions", nargs="*", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    fractions = args.fractions or cfg["evaluation"].get("data_fractions", [1.0, 0.5, 0.25, 0.1])
    data = prepare_data(cfg, seed=args.seed)
    ts, ta, tns, _ = data["test"]

    results = {v: {} for v in args.variants}
    for frac in fractions:
        for v in args.variants:
            trainer, info = train_variant(v, data, cfg, seed=args.seed, epochs=args.epochs, data_fraction=frac)
            m = one_step_metrics(trainer.model, ts, ta, tns)
            results[v][f"frac_{frac}"] = {"rmse": m["rmse"], "n_train": info["n_train"]}
            print(f"[P2B] {v} frac={frac}: RMSE={m['rmse']:.4f} (n_train={info['n_train']})")

    save_json("data_efficiency.json", {"timestamp": datetime.now().isoformat(),
                                       "seed": args.seed, "fractions": fractions, "variants": results})
    append_registry({"experiment": "p2b_data_efficiency", "seed": args.seed,
                     "timestamp": datetime.now().isoformat()})
    print("[P2B] Wrote results/p2b/data_efficiency.json")


if __name__ == "__main__":
    main()
