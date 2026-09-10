#!/usr/bin/env python3
"""Phase 14 — Resource robustness + coupled resource x observation grid (spec §21, §22)."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.experiment import ELIXIRConfig
from experiments.p2b_common import CKPT_DIR, load_config, save_json, append_registry
from evaluation.evaluate_robustness import resource_observation_grid

VARIANTS = ["A", "G"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/p2b.yaml")
    parser.add_argument("--variants", nargs="*", default=VARIANTS)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--obs-levels", nargs="*", type=float, default=None)
    parser.add_argument("--resource-levels", nargs="*", default=None)
    parser.add_argument("--dynamics-seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.config)
    checkpoint = cfg["logging"]["rc_checkpoint"]
    seeds = args.seeds or cfg["evaluation"]["rl_seeds"]
    obs_levels = args.obs_levels or [1.0, 0.5, 0.25]
    res_levels = args.resource_levels or cfg["evaluation"]["resource_levels"]

    base = ELIXIRConfig(max_steps=120, benchmark_episodes=int(cfg["evaluation"].get("benchmark_episodes", 50)))
    base.logging = dict(base.logging); base.logging["rc_checkpoint"] = checkpoint

    dyn_ckpts = {}
    for v in args.variants:
        if v != "A":
            c = CKPT_DIR / f"p2b_{v}_seed{args.dynamics_seed}.pt"
            dyn_ckpts[v] = str(c) if c.exists() else None

    # evaluate_robustness uses a single dynamics_ckpt; pass G's if present
    dyn = dyn_ckpts.get("G")
    grid = resource_observation_grid(args.variants, base, checkpoint, seeds, res_levels, obs_levels, dyn)

    save_json("resource_robustness.json", {
        "timestamp": datetime.now().isoformat(), "seeds": seeds,
        "resource_levels": res_levels, "observation_levels": obs_levels, "grid": grid,
    })
    append_registry({"experiment": "p2b_resource_robustness", "seeds": seeds,
                     "timestamp": datetime.now().isoformat()})
    print("[P2B] Wrote results/p2b/resource_robustness.json")


if __name__ == "__main__":
    main()
