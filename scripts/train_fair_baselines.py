#!/usr/bin/env python3
"""Train fair RL baselines with matched 250k-step budget."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rl.algorithms.fair_baseline_trainer import (
    CANONICAL_TIMESTEPS,
    ensure_pretrained_registrations,
    train_fair_dqn,
    train_vanilla_ppo,
)


def main():
    parser = argparse.ArgumentParser(description="Train fair RL baselines")
    parser.add_argument("--timesteps", type=int, default=CANONICAL_TIMESTEPS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--policy", choices=["ppo", "dqn", "all", "register"], default="all")
    args = parser.parse_args()

    if args.policy in ("register", "all"):
        ensure_pretrained_registrations()
        print("[ELIXIR] Registered Safe PPO + RC-Safe-PPO checkpoints")

    if args.policy in ("ppo", "all"):
        rec = train_vanilla_ppo(total_timesteps=args.timesteps, seed=args.seed)
        print(f"[ELIXIR] PPO trained: {rec.checkpoint} ({rec.runtime_seconds:.0f}s)")

    if args.policy in ("dqn", "all"):
        rec = train_fair_dqn(total_timesteps=args.timesteps, seed=args.seed)
        print(f"[ELIXIR] DQN trained: {rec.checkpoint} ({rec.runtime_seconds:.0f}s)")


if __name__ == "__main__":
    main()
