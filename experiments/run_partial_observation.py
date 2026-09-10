#!/usr/bin/env python3
"""Phase 13 — Partial-observation RL benchmark (primary novelty test, spec §19).

Evaluates variants A / C / D / G at observation availability 1.0/0.75/0.5/0.25
with the primary 5-seed protocol. Writes results/p2b/partial_observation.json.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.experiment import ELIXIRConfig
from experiments.p2b_common import CKPT_DIR, load_config, save_json, append_registry
from evaluation.evaluate_p2b import evaluate_variant_multiseed

VARIANTS = ["A", "C", "D", "G"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/p2b.yaml")
    parser.add_argument("--variants", nargs="*", default=VARIANTS)
    parser.add_argument("--obs-levels", nargs="*", type=float, default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--dynamics-seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.config)
    checkpoint = cfg["logging"]["rc_checkpoint"]
    obs_levels = args.obs_levels or cfg["evaluation"]["observation_levels"]
    seeds = args.seeds or cfg["evaluation"]["rl_seeds"]

    base = ELIXIRConfig(max_steps=120, benchmark_episodes=int(cfg["evaluation"].get("benchmark_episodes", 50)))
    base.logging = dict(base.logging); base.logging["rc_checkpoint"] = checkpoint

    results = {}
    for avail in obs_levels:
        cell = f"obs{avail}"
        results[cell] = {}
        for v in args.variants:
            dyn = None
            if v != "A":
                c = CKPT_DIR / f"p2b_{v}_seed{args.dynamics_seed}.pt"
                dyn = str(c) if c.exists() else None
            block = evaluate_variant_multiseed(v, base, checkpoint, seeds, "R0", float(avail), dyn)
            results[cell][v] = block
            print(f"[P2B] obs={avail} {v}: mortality={block['mortality']['mean']:.3f} "
                  f"± {block['mortality']['sd']:.3f} (n={block['mortality']['n_seeds']})")

    save_json("partial_observation.json", {
        "timestamp": datetime.now().isoformat(),
        "seeds": seeds, "observation_levels": obs_levels,
        "canonical_rc_safe_ppo_R0_full": 0.416, "results": results,
    })
    append_registry({"experiment": "p2b_partial_observation", "seeds": seeds,
                     "timestamp": datetime.now().isoformat()})
    print("[P2B] Wrote results/p2b/partial_observation.json")


if __name__ == "__main__":
    main()
