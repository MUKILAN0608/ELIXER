#!/usr/bin/env python3
"""Run NeurIPS / GlobalSouthAI primary benchmark and generate paper artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.experiment import ELIXIRConfig
from experiments.studies import run_neurips_primary_benchmark


def main():
    config_path = ROOT / "config/experiments/neurips_primary.yaml"
    config = ELIXIRConfig.from_yaml(str(config_path))
    print("[ELIXIR] NeurIPS primary benchmark (multiseed, resource + partial obs)")
    out = run_neurips_primary_benchmark(config)
    print(f"[ELIXIR] Results: {out['output_dir']}")
    print(f"[ELIXIR] Summary: {out['output_dir']}/NEURIPS_PRIMARY.md")

    import subprocess
    subprocess.run([sys.executable, str(ROOT / "scripts/generate_research_report.py")], check=False)


if __name__ == "__main__":
    main()
