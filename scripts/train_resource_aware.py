#!/usr/bin/env python3
"""Train resource-aware Adaptive Safe PPO (Phase E)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_and_benchmark import train_and_benchmark


def main():
    parser = argparse.ArgumentParser(description="Train resource-aware ELIXIR policy")
    parser.add_argument(
        "--curriculum",
        choices=["mixed", "severe", "main_track"],
        default="mixed",
        help="mixed = Model B (R0–R2), severe = Model C (R1–R20), main_track = coupled resource+obs",
    )
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg_name = {
        "mixed": "config/train_resource_aware_mixed.yaml",
        "severe": "config/train_resource_aware_severe.yaml",
        "main_track": "config/train_main_track.yaml",
    }[args.curriculum]
    if args.timesteps:
        import yaml
        path = ROOT / cfg_name
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        data["total_timesteps"] = args.timesteps
        tmp = ROOT / "config" / f"_tmp_train_{args.curriculum}.yaml"
        tmp.write_text(yaml.dump(data), encoding="utf-8")
        cfg_name = str(tmp.relative_to(ROOT))

    print(f"[ELIXIR] Resource-aware training: {args.curriculum} curriculum")
    out = train_and_benchmark(str(ROOT / cfg_name), resume=args.resume, benchmark_only=False)
    print(f"[ELIXIR] Training complete: {out.get('model_path')}")


if __name__ == "__main__":
    main()
