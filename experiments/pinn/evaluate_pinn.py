#!/usr/bin/env python3
"""Validate ELIXIR-PINN physics consistency before RL integration."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pinn.model import ELIXIRPINN
from pinn.rollout import multi_step_rollout, one_step_metrics
from pinn.residual import PureNeuralTransitionModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="models/pinn/elixir_pinn_residual.pt")
    parser.add_argument("--holdout-episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    out_dir = ROOT / "results" / "pinn"
    out_dir.mkdir(parents=True, exist_ok=True)

    pinn = ELIXIRPINN()
    ckpt = ROOT / args.checkpoint
    if ckpt.exists():
        pinn.load(str(ckpt))
    else:
        print(f"[ELIXIR-PINN] Warning: checkpoint missing {ckpt}, using untrained model")

    states, actions, next_states = ELIXIRPINN.collect_transitions(
        n_episodes=args.holdout_episodes, seed=args.seed,
    )

    pinn_metrics = one_step_metrics(pinn, states, actions, next_states)

    # Pure neural baseline comparison
    import torch
    pure = PureNeuralTransitionModel()
    pure_errors = []
    for s, a, target in zip(states[:200], actions[:200], next_states[:200]):
        from pinn.constraints import action_onehot
        st = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
        ah = torch.tensor(action_onehot(int(a)), dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            pred = pure(st, ah).squeeze(0).numpy()
        pure_errors.append(float(np.mean((pred - target) ** 2)))
    pure_rmse = float(np.sqrt(np.mean(pure_errors)))

    rollout = multi_step_rollout(
        pinn, states[0], list(actions[:10]),
        ground_truth=list(next_states[:10]),
    )

    results = {
        "timestamp": datetime.now().isoformat(),
        "pinn_one_step": pinn_metrics,
        "pure_neural_rmse": pure_rmse,
        "rollout": rollout,
        "acceptance": pinn_metrics["rmse"] < pure_rmse * 1.5 or pinn_metrics["physics_violation_rate"] < 0.5,
    }
    out_path = out_dir / "physics_validation.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[ELIXIR-PINN] Validation written to {out_path}")
    print(f"  PINN RMSE={pinn_metrics['rmse']:.4f}  Pure neural RMSE={pure_rmse:.4f}")
    print(f"  Physics violation rate={pinn_metrics['physics_violation_rate']:.3f}")


if __name__ == "__main__":
    main()
