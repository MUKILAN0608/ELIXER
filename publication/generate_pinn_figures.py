#!/usr/bin/env python3
"""Generate PINN figures from results JSON (Phase 34 step 22)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "publication" / "pinn_figures"
PINN = ROOT / "results" / "pinn"


def _load(name: str) -> dict:
    p = PINN / name
    return json.loads(p.read_text()) if p.exists() else {}


def plot_benchmark():
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    data = _load("main_benchmark.json")
    variants = data.get("variants", {})
    if not variants:
        return
    names = list(variants.keys())
    means = [variants[k]["mortality_mean"] * 100 for k in names]
    stds = [variants[k].get("mortality_std", 0) * 100 for k in names]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(names, means, yerr=stds, capsize=4, color="steelblue")
    ax.set_ylabel("Mortality (%)")
    ax.set_title("ELIXIR-PINN Benchmark Variants")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(FIGURES / "main_benchmark_mortality.png", dpi=150)
    plt.close(fig)


def plot_physics():
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    val = _load("physics_validation.json")
    abl = _load("physics_ablation.json")
    if not val and not abl:
        return
    labels, rmses = [], []
    if val:
        labels.append("PINN")
        rmses.append(val.get("pinn_one_step", {}).get("rmse", 0))
        labels.append("Pure neural")
        rmses.append(val.get("pure_neural_rmse", 0))
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(labels, rmses, color=["#2ecc71", "#e74c3c"])
    ax.set_ylabel("One-step RMSE")
    ax.set_title("Physics vs Pure Neural Dynamics")
    fig.tight_layout()
    fig.savefig(FIGURES / "physics_rmse_comparison.png", dpi=150)
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_physics()
    plot_benchmark()
    print(f"[ELIXIR-PINN] Figures in {FIGURES}")


if __name__ == "__main__":
    main()
