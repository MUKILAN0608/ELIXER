#!/usr/bin/env python3
"""Run NeurIPS main-track benchmark (coupled constraints + RC-Safe-PPO++)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.experiment import ELIXIRConfig
from experiments.studies import run_neurips_main_track_benchmark


def main():
    config_path = ROOT / "config/experiments/neurips_main_track.yaml"
    config = ELIXIRConfig.from_yaml(str(config_path))
    print("[ELIXIR] NeurIPS main-track benchmark (coupled constraints, multiseed)")
    out = run_neurips_main_track_benchmark(config)
    print(f"[ELIXIR] Results: {out['output_dir']}")
    print(f"[ELIXIR] Summary: {out['output_dir']}/NEURIPS_MAIN_TRACK.md")

    mt_ckpt = ROOT / "models/main_track/adaptive_safe_ppo.zip"
    if not mt_ckpt.exists():
        print(
            "[ELIXIR] NOTE: RC-Safe-PPO++ checkpoint missing. Train with:\n"
            "  python scripts/train_resource_aware.py --curriculum main_track --timesteps 250000"
        )


if __name__ == "__main__":
    main()
