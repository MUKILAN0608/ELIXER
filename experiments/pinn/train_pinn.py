#!/usr/bin/env python3
"""Train ELIXIR-PINN residual model on simulator transitions."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

try:
    import torch
except ImportError:
    print("[ELIXIR-PINN] PyTorch required for training")
    sys.exit(1)

from pinn.model import ELIXIRPINN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="models/pinn/elixir_pinn_residual.pt")
    args = parser.parse_args()

    out_dir = ROOT / "results" / "pinn"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[ELIXIR-PINN] Collecting transitions ({args.episodes} episodes)...")
    states, actions, next_states = ELIXIRPINN.collect_transitions(
        n_episodes=args.episodes, seed=args.seed,
    )
    print(f"[ELIXIR-PINN] Collected {len(states)} transitions")

    pinn = ELIXIRPINN()
    optimizer = torch.optim.Adam(pinn.residual.parameters(), lr=args.lr)

    t0 = time.time()
    history = []
    n = len(states)
    for epoch in range(args.epochs):
        idx = torch.randperm(n).numpy() if hasattr(torch, "randperm") else __import__("numpy").random.permutation(n)
        epoch_loss = []
        for start in range(0, n, args.batch_size):
            batch_idx = idx[start : start + args.batch_size]
            metrics = pinn.train_step(
                states[batch_idx], actions[batch_idx], next_states[batch_idx], optimizer,
            )
            epoch_loss.append(metrics["total"])
        avg = sum(epoch_loss) / max(len(epoch_loss), 1)
        history.append(avg)
        if (epoch + 1) % 20 == 0:
            print(f"[ELIXIR-PINN] Epoch {epoch+1}/{args.epochs} loss={avg:.4f}")

    runtime = time.time() - t0
    ckpt_path = ROOT / args.output
    pinn.save(str(ckpt_path))

    meta = {
        "timestamp": datetime.now().isoformat(),
        "epochs": args.epochs,
        "episodes": args.episodes,
        "n_transitions": n,
        "seed": args.seed,
        "runtime_seconds": runtime,
        "final_loss": history[-1] if history else None,
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
        "parameters": sum(p.numel() for p in pinn.residual.parameters()),
    }
    (out_dir / "train_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[ELIXIR-PINN] Saved {ckpt_path} ({runtime:.1f}s)")


if __name__ == "__main__":
    main()
