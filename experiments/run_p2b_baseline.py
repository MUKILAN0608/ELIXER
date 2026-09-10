#!/usr/bin/env python3
"""Phase 4/12 — Train dynamics variants and evaluate one-step + consistency.

Trains the A-H ablation ladder dynamics models (A has no dynamics) on a
trajectory-split dataset and reports test-set RMSE, PCE, PhCE, BCE.
Writes results/p2b/constraint_metrics.json and checkpoints.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.p2b_common import (
    CKPT_DIR, load_config, prepare_data, train_variant, inference_latency,
    save_json, append_registry, provenance_entry, write_provenance,
)
from evaluation.evaluate_dynamics import one_step_metrics

VARIANTS = ["B", "C", "D", "E", "F", "G", "H"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/p2b.yaml")
    parser.add_argument("--variants", nargs="*", default=VARIANTS)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data = prepare_data(cfg, seed=args.seed)
    ts, ta, tns, _ = data["test"]

    results = {}
    prov = []
    for v in args.variants:
        trainer, info = train_variant(v, data, cfg, seed=args.seed, epochs=args.epochs)
        test_metrics = one_step_metrics(trainer.model, ts, ta, tns)
        latency = inference_latency(trainer)
        ckpt = CKPT_DIR / f"p2b_{v}_seed{args.seed}.pt"
        trainer.save(str(ckpt))
        results[v] = {
            "test": test_metrics,
            "val": info["val_metrics"],
            "parameters": info["parameters"],
            "runtime_seconds": info["runtime_seconds"],
            "inference_latency_ms": latency,
            "checkpoint": str(ckpt.relative_to(ROOT)),
        }
        prov.append(provenance_entry(cfg, {"experiment": "p2b_baseline", "variant": v, "seed": args.seed,
                                           "checkpoint": str(ckpt.relative_to(ROOT)),
                                           "parameters": info["parameters"]}))
        print(f"[P2B] {v}: test RMSE={test_metrics['rmse']:.4f} "
              f"PCE={test_metrics['pce']:.4f} PhCE={test_metrics['phce']:.4f} BCE={test_metrics['bce']:.4f} "
              f"params={info['parameters']}")

    save_json("constraint_metrics.json", {"timestamp": datetime.now().isoformat(),
                                          "seed": args.seed, "variants": results})
    append_registry({"experiment": "p2b_baseline", "seed": args.seed,
                     "timestamp": datetime.now().isoformat(), "variants": list(args.variants)})
    write_provenance(prov)
    print("[P2B] Wrote results/p2b/constraint_metrics.json")


if __name__ == "__main__":
    main()
