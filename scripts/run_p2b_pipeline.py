#!/usr/bin/env python3
"""ELIXIR-P2B master pipeline (spec §50 phased order).

Runs phases sequentially with checkpointing. Each phase writes results and the
experiment registry; on failure it stops and reports (spec §51).

Usage:
    python scripts/run_p2b_pipeline.py --stage dynamics
    python scripts/run_p2b_pipeline.py --stage rl
    python scripts/run_p2b_pipeline.py --stage all
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(module_args, label):
    print(f"\n===== [P2B] {label} =====", flush=True)
    rc = subprocess.call([sys.executable, "-m", *module_args], cwd=str(ROOT))
    if rc != 0:
        print(f"[P2B] STOP: phase '{label}' failed (exit {rc}).")
        sys.exit(rc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["dynamics", "rl", "all"], default="all")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.stage in ("dynamics", "all"):
        run(["experiments.run_p2b_baseline", "--epochs", str(args.epochs), "--seed", str(args.seed)],
            "Phase 4/12 dynamics baseline")
        run(["experiments.run_multistep_dynamics", "--epochs", str(args.epochs), "--seed", str(args.seed)],
            "Phase 16 multi-step dynamics")
        run(["experiments.run_p2b_ablation", "--seed", str(args.seed)], "Phase 12 ablation ladder")
        run(["experiments.run_distribution_shift", "--epochs", str(args.epochs), "--seed", str(args.seed)],
            "Phase 17 distribution shift")
        run(["experiments.run_data_efficiency", "--epochs", str(args.epochs), "--seed", str(args.seed)],
            "Phase 18 data efficiency")

    if args.stage in ("rl", "all"):
        run(["experiments.run_partial_observation"], "Phase 13 partial observation (5-seed)")
        run(["experiments.run_resource_robustness"], "Phase 14 resource robustness")

    run(["publication.generate_p2b_results"], "Phase 20 publication")
    print("\n[P2B] Pipeline complete.")


if __name__ == "__main__":
    main()
