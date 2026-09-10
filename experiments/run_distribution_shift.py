#!/usr/bin/env python3
"""Phase 17 — Distribution shift (spec §24).

Train dynamics on nominal phenotypes, evaluate one-step + multi-step prediction
on held-out SEVERE phenotypes (unseen distribution). Reports prediction error
and scientific consistency under shift. No training on the shifted set.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.p2b_common import CKPT_DIR, load_config, prepare_data, train_variant, save_json, append_registry
from evaluation.evaluate_dynamics import one_step_metrics, multistep_metrics, group_by_trajectory
from models.scientific_dynamics import collect_transitions_with_ids

VARIANTS = ["B", "D", "G"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/p2b.yaml")
    parser.add_argument("--variants", nargs="*", default=VARIANTS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    # nominal training data
    data = prepare_data(cfg, seed=args.seed)
    # held-out severe distribution (unseen phenotype/scenario)
    ss, sa, sns, stid = collect_transitions_with_ids(
        n_episodes=30, seed=args.seed + 999, severity="severe",
    )
    grouped = group_by_trajectory(ss, sa, sns, stid)

    results = {}
    for v in args.variants:
        trainer, info = train_variant(v, data, cfg, seed=args.seed, epochs=args.epochs)
        nominal = one_step_metrics(trainer.model, *data["test"][:3])
        shifted = one_step_metrics(trainer.model, ss, sa, sns)
        ms_shift = multistep_metrics(trainer.model, grouped, horizons=(1, 5, 10))
        results[v] = {
            "nominal_test": nominal,
            "shifted_severe": shifted,
            "shifted_multistep": ms_shift,
            "degradation_rmse": shifted["rmse"] - nominal["rmse"],
        }
        print(f"[P2B] {v}: nominal RMSE={nominal['rmse']:.4f} shifted RMSE={shifted['rmse']:.4f} "
              f"delta={results[v]['degradation_rmse']:+.4f}")

    save_json("distribution_shift.json", {"timestamp": datetime.now().isoformat(),
                                          "seed": args.seed, "variants": results})
    append_registry({"experiment": "p2b_distribution_shift", "seed": args.seed,
                     "timestamp": datetime.now().isoformat()})
    print("[P2B] Wrote results/p2b/distribution_shift.json")


if __name__ == "__main__":
    main()
