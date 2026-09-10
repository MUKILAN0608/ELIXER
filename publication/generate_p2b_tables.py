#!/usr/bin/env python3
"""Thin wrapper: generate ELIXIR-P2B tables (delegates to generate_p2b_results)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from publication.generate_p2b_results import (
    table_constraint_metrics, table_multistep, table_partial_observation,
    table_main_mortality, tex_from_csv, TABLES,
)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    table_constraint_metrics()
    table_multistep()
    table_partial_observation()
    table_main_mortality()
    tex_from_csv("table6_scientific_consistency.csv", "table6_scientific_consistency.tex",
                 "Scientific consistency and cost across the ablation ladder.", "tab:p2b_consistency")
    tex_from_csv("table5_dynamics_prediction.csv", "table5_dynamics_prediction.tex",
                 "Multi-step dynamics prediction error.", "tab:p2b_dynamics")
    tex_from_csv("table3_partial_observation.csv", "table3_partial_observation.tex",
                 "Partial-observation mortality (5 seeds).", "tab:p2b_partial")
    print(f"[P2B] Tables in {TABLES}")


if __name__ == "__main__":
    main()
