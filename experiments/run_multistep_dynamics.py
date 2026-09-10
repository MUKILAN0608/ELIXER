#!/usr/bin/env python3
"""Phase 16/23 — Multi-step dynamics prediction for the P2B ablation ladder.

Evaluates 1/5/10/20-step rollout RMSE + drift + consistency on held-out
trajectories. Writes results/p2b/multistep_dynamics.json and ablations/.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.p2b_common import CKPT_DIR, load_config, prepare_data, train_variant, save_json, append_registry
from evaluation.evaluate_dynamics import multistep_metrics, group_by_trajectory

VARIANTS = ["B", "C", "D", "G", "H"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/p2b.yaml")
    parser.add_argument("--variants", nargs="*", default=VARIANTS)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.config)
    horizons = tuple(cfg["evaluation"].get("multistep_horizons", [1, 5, 10, 20]))
    data = prepare_data(cfg, seed=args.seed)
    ts, ta, tns, ttid = data["test"]
    grouped = group_by_trajectory(ts, ta, tns, ttid)

    results = {}
    for v in args.variants:
        ckpt = CKPT_DIR / f"p2b_{v}_seed{args.seed}.pt"
        if ckpt.exists():
            import torch
            from models.scientific_dynamics import ScientificDynamicsModel, P2BComponents
            m = cfg["model"]
            model = ScientificDynamicsModel(
                components=P2BComponents.for_variant(v), gnn_type=m["gnn"]["type"],
                gnn_hidden=m["gnn"]["hidden_dim"], gnn_layers=m["gnn"]["layers"],
                gnn_heads=m["gnn"].get("heads", 2), latent_dim=m["dynamics"].get("latent_dim", 32),
                dyn_hidden=m["dynamics"]["hidden_dim"], solver=m["dynamics"].get("solver", "rk4"),
                step_size=m["dynamics"].get("step_size", 0.25), graph_path=cfg["graphs"]["physiological"],
            )
            model.load_state_dict(torch.load(str(ckpt), map_location="cpu", weights_only=True))
        else:
            trainer, _ = train_variant(v, data, cfg, seed=args.seed, epochs=args.epochs)
            model = trainer.model
        results[v] = multistep_metrics(model, grouped, horizons=horizons)
        h1 = results[v].get(f"h{horizons[0]}", {})
        hlast = results[v].get(f"h{horizons[-1]}", {})
        print(f"[P2B] {v}: h{horizons[0]} RMSE={h1.get('rmse'):.4f}  "
              f"h{horizons[-1]} RMSE={hlast.get('rmse'):.4f} drift={hlast.get('rollout_drift'):.4f}")

    save_json("multistep_dynamics.json", {"timestamp": datetime.now().isoformat(),
                                          "seed": args.seed, "horizons": list(horizons), "variants": results})
    append_registry({"experiment": "p2b_multistep", "seed": args.seed, "timestamp": datetime.now().isoformat()})
    print("[P2B] Wrote results/p2b/multistep_dynamics.json")


if __name__ == "__main__":
    main()
