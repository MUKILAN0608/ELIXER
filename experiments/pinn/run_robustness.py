#!/usr/bin/env python3
"""ELIXIR-PINN robustness across resource and observation regimes."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from config.experiment import ELIXIRConfig
from experiments.pinn.run_elixir_pinn_benchmark import VARIANTS, _eval_variant
from pinn.model import ELIXIRPINN
from pinn.policy_wrappers import LearnedDynamicsPolicy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/elixir_pinn/pinn_robustness.yaml")
    args = parser.parse_args()

    config = ELIXIRConfig.from_yaml(str(ROOT / args.config))
    pinn = ELIXIRPINN()
    ckpt = ROOT / "models/pinn/elixir_pinn_residual.pt"
    if ckpt.exists():
        pinn.load(str(ckpt))

    learned = LearnedDynamicsPolicy(None)
    states, actions, next_states = ELIXIRPINN.collect_transitions(n_episodes=50)
    learned.fit_on_transitions(states, actions, next_states, steps=30)

    conditions = config.logging.get("conditions") or [
        {"name": "R0_full", "resource_regime": "R0", "observation_availability": 1.0},
        {"name": "R0_partial", "resource_regime": "R0", "observation_availability": 0.5},
        {"name": "R1_full", "resource_regime": "R1", "observation_availability": 1.0},
    ]

    results: Dict[str, Any] = {}
    seeds = config.seeds or [42, 123, 2026]

    for cond in conditions:
        cname = cond["name"]
        results[cname] = {}
        avail = float(cond.get("observation_availability", 1.0))
        for vname, vmode in VARIANTS:
            morts = []
            for seed in seeds:
                cfg = ELIXIRConfig(**config.to_dict())
                cfg.seed = int(seed)
                cfg.resource_regime = cond.get("resource_regime", "R0")
                cfg.observation_availability = avail
                cfg.observation_constraints = {
                    "enabled": avail < 1.0,
                    "availability": avail,
                    "mask_mode": "derived",
                    "mask_fill": "unknown",
                }
                m = _eval_variant(cfg, vname, vmode, pinn, learned)
                if "error" not in m:
                    morts.append(m.get("mortality_rate", 1.0))
            results[cname][vname] = {
                "mortality_mean": float(np.mean(morts)) if morts else float("nan"),
                "mortality_std": float(np.std(morts, ddof=1)) if len(morts) > 1 else 0.0,
                "n_seeds": len(morts),
            }

    out_dir = ROOT / "results" / "pinn"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"timestamp": datetime.now().isoformat(), "results": results}
    (out_dir / "robustness.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[ELIXIR-PINN] Robustness results: {out_dir / 'robustness.json'}")


if __name__ == "__main__":
    main()
