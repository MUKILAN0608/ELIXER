#!/usr/bin/env python3
"""Phase 14 diagnostic — Scientific Constraint Disagreement vs prediction error (spec §14, H9).

Loads a trained variant checkpoint and computes the correlation between
per-sample SCD and per-sample prediction error on held-out test data.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from experiments.p2b_common import CKPT_DIR, load_config, prepare_data, save_json, append_registry
from evaluation.evaluate_constraints import scd_vs_error_correlation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/p2b.yaml")
    parser.add_argument("--variant", default="G")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from models.scientific_dynamics import ScientificDynamicsModel, P2BComponents

    cfg = load_config(args.config)
    data = prepare_data(cfg, seed=args.seed)
    ts, ta, tns, _ = data["test"]

    m = cfg["model"]
    model = ScientificDynamicsModel(
        components=P2BComponents.for_variant(args.variant), gnn_type=m["gnn"]["type"],
        gnn_hidden=m["gnn"]["hidden_dim"], gnn_layers=m["gnn"]["layers"],
        gnn_heads=m["gnn"].get("heads", 2), latent_dim=m["dynamics"].get("latent_dim", 32),
        dyn_hidden=m["dynamics"]["hidden_dim"], solver=m["dynamics"].get("solver", "rk4"),
        step_size=m["dynamics"].get("step_size", 0.25), graph_path=cfg["graphs"]["physiological"],
    )
    ckpt = CKPT_DIR / f"p2b_{args.variant}_seed{args.seed}.pt"
    if ckpt.exists():
        model.load_state_dict(torch.load(str(ckpt), map_location="cpu", weights_only=True))
    model.eval()

    s = torch.tensor(ts, dtype=torch.float32)
    a = torch.zeros(len(ta), 6)
    for i, act in enumerate(ta):
        a[i, int(act)] = 1.0
    with torch.no_grad():
        pred = model.predict_next(s, a).cpu().numpy()

    result = scd_vs_error_correlation(pred, np.asarray(tns, dtype=np.float32))
    result["variant"] = args.variant
    result["timestamp"] = datetime.now().isoformat()
    save_json("statistics/scd_analysis.json", result)
    append_registry({"experiment": "p2b_scd_analysis", "variant": args.variant,
                     "seed": args.seed, "timestamp": datetime.now().isoformat()})
    print(f"[P2B] SCD vs error correlation ({args.variant}): {result['scd_error_correlation']:.4f}")


if __name__ == "__main__":
    main()
