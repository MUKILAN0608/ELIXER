#!/usr/bin/env python3
"""Collect reproducibility metadata for ELIXIR experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from config.experiment import ELIXIRConfig
from experiments.study_utils import collect_metadata


def main():
    parser = argparse.ArgumentParser(description="Collect ELIXIR experiment metadata")
    parser.add_argument("--config", default="config/experiments/baseline.yaml")
    parser.add_argument("--output", default="results/metadata_snapshot.json")
    args = parser.parse_args()

    config = ELIXIRConfig.from_yaml(args.config)
    meta = collect_metadata(config)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"[ELIXIR] Metadata saved: {out}")


if __name__ == "__main__":
    main()
