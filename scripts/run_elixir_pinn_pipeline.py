#!/usr/bin/env python3
"""Run full ELIXIR-PINN pipeline per detail.tex Phase 34."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.experiment import ELIXIRConfig
from experiments.pinn.studies import run_elixir_pinn_pipeline
from publication.generate_pinn_results import main as generate_pinn_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/elixir_pinn/pinn_full.yaml")
    args = parser.parse_args()
    config = ELIXIRConfig.from_yaml(str(ROOT / args.config))
    print("[ELIXIR-PINN] Starting pipeline...")
    result = run_elixir_pinn_pipeline(config)
    print(f"[ELIXIR-PINN] Pipeline complete: {result['output_dir']}")
    generate_pinn_results()
    print("[ELIXIR-PINN] Publication artifacts generated.")


if __name__ == "__main__":
    main()
