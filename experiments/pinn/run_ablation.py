#!/usr/bin/env python3
"""Physics ablation: pure neural vs physics-informed dynamics."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from pinn.model import ELIXIRPINN
from pinn.rollout import one_step_metrics
from pinn.residual import PureNeuralTransitionModel

try:
    import torch
except ImportError:
    torch = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="models/pinn/elixir_pinn_residual.pt")
    parser.add_argument("--episodes", type=int, default=50)
    args = parser.parse_args()

    out_dir = ROOT / "results" / "pinn"
    out_dir.mkdir(parents=True, exist_ok=True)

    states, actions, next_states = ELIXIRPINN.collect_transitions(n_episodes=args.episodes)

    pinn = ELIXIRPINN()
    ckpt = ROOT / args.checkpoint
    if ckpt.exists():
        pinn.load(str(ckpt))
    pinn_results = one_step_metrics(pinn, states, actions, next_states)

    pure_preds = []
    if torch is not None:
        pure = PureNeuralTransitionModel()
        opt = torch.optim.Adam(pure.parameters(), lr=1e-3)
        for _ in range(50):
            idx = np.random.choice(len(states), min(64, len(states)), replace=False)
            st = torch.tensor(states[idx], dtype=torch.float32)
            from pinn.constraints import action_onehot
            ah = torch.stack([torch.tensor(action_onehot(int(a)), dtype=torch.float32) for a in actions[idx]])
            tgt = torch.tensor(next_states[idx], dtype=torch.float32)
            pred = pure(st, ah)
            loss = torch.nn.functional.mse_loss(pred, tgt)
            opt.zero_grad()
            loss.backward()
            opt.step()
        for s, a in zip(states, actions):
            st = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
            ah = torch.tensor(action_onehot(int(a)), dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                pure_preds.append(pure(st, ah).squeeze(0).numpy())
        pure_preds = np.array(pure_preds)
        pure_rmse = float(np.sqrt(np.mean((pure_preds - next_states) ** 2)))
    else:
        pure_rmse = float("nan")

    ablation = {
        "timestamp": datetime.now().isoformat(),
        "physics_informed": pinn_results,
        "pure_neural_rmse": pure_rmse,
        "delta_rmse": pure_rmse - pinn_results["rmse"],
    }
    (out_dir / "physics_ablation.json").write_text(json.dumps(ablation, indent=2), encoding="utf-8")
    print(f"[ELIXIR-PINN] Ablation saved. PINN RMSE={pinn_results['rmse']:.4f} Pure={pure_rmse:.4f}")


if __name__ == "__main__":
    main()
