#!/usr/bin/env python3
"""ELIXIR-P2B figure generation (spec §35). All figures answer a research question."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "p2b"
FIG = ROOT / "publication" / "p2b_figures"


def _load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else {}


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def fig_one_step_rmse():
    cm = _load("constraint_metrics.json").get("variants", {})
    if not cm:
        return
    plt = _mpl()
    vs = list(cm.keys()); rmses = [cm[v]["test"]["rmse"] for v in vs]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(vs, rmses, color="steelblue")
    ax.set_ylabel("One-step RMSE"); ax.set_title("Fig 3: One-step dynamics RMSE (ablation ladder)")
    fig.tight_layout(); fig.savefig(FIG / "fig3_one_step_rmse.png", dpi=150)
    fig.savefig(FIG / "fig3_one_step_rmse.pdf"); plt.close(fig)


def fig_multistep():
    ms = _load("multistep_dynamics.json")
    variants = ms.get("variants", {})
    if not variants:
        return
    plt = _mpl()
    horizons = ms.get("horizons", [1, 5, 10, 20])
    fig, ax = plt.subplots(figsize=(7, 4))
    for v, hd in variants.items():
        ys = [hd.get(f"h{h}", {}).get("rmse", float("nan")) for h in horizons]
        ax.plot(horizons, ys, marker="o", label=v)
    ax.set_xlabel("Horizon (steps)"); ax.set_ylabel("Rollout RMSE")
    ax.set_title("Fig 4: Multi-step rollout error"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "fig4_multistep_rollout.png", dpi=150)
    fig.savefig(FIG / "fig4_multistep_rollout.pdf"); plt.close(fig)


def fig_consistency():
    cm = _load("constraint_metrics.json").get("variants", {})
    if not cm:
        return
    plt = _mpl()
    import numpy as np
    vs = list(cm.keys())
    pce = [cm[v]["test"]["pce"] for v in vs]
    phce = [cm[v]["test"]["phce"] for v in vs]
    bce = [cm[v]["test"]["bce"] for v in vs]
    x = np.arange(len(vs)); w = 0.25
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - w, pce, w, label="PCE")
    ax.bar(x, phce, w, label="PhCE")
    ax.bar(x + w, bce, w, label="BCE")
    ax.set_xticks(x); ax.set_xticklabels(vs)
    ax.set_ylabel("Consistency error"); ax.set_title("Fig 9: Scientific consistency")
    ax.legend(); fig.tight_layout()
    fig.savefig(FIG / "fig9_consistency.png", dpi=150); fig.savefig(FIG / "fig9_consistency.pdf"); plt.close(fig)


def fig_partial_obs():
    po = _load("partial_observation.json").get("results", {})
    if not po:
        return
    plt = _mpl()
    cells = sorted(po.keys(), key=lambda c: -float(c.replace("obs", "")))
    variants = sorted({v for c in po.values() for v in c})
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = [float(c.replace("obs", "")) for c in cells]
    for v in variants:
        ys = [po[c].get(v, {}).get("mortality", {}).get("mean", float("nan")) for c in cells]
        ax.plot(xs, ys, marker="o", label=v)
    ax.set_xlabel("Observation availability"); ax.set_ylabel("Mortality")
    ax.set_title("Fig 6: Partial-observation mortality"); ax.legend()
    ax.invert_xaxis(); fig.tight_layout()
    fig.savefig(FIG / "fig6_partial_observation.png", dpi=150)
    fig.savefig(FIG / "fig6_partial_observation.pdf"); plt.close(fig)


def fig_data_efficiency():
    de = _load("data_efficiency.json").get("variants", {})
    if not de:
        return
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(7, 4))
    for v, fr in de.items():
        keys = sorted(fr.keys(), key=lambda k: float(k.split("_")[1]))
        xs = [float(k.split("_")[1]) for k in keys]
        ys = [fr[k]["rmse"] for k in keys]
        ax.plot(xs, ys, marker="o", label=v)
    ax.set_xlabel("Training data fraction"); ax.set_ylabel("Test RMSE")
    ax.set_title("Fig 12: Data-efficiency curve"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "fig12_data_efficiency.png", dpi=150)
    fig.savefig(FIG / "fig12_data_efficiency.pdf"); plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    for fn in [fig_one_step_rmse, fig_multistep, fig_consistency, fig_partial_obs, fig_data_efficiency]:
        try:
            fn()
        except Exception as e:
            print(f"[P2B] {fn.__name__} skipped: {e}")
    print(f"[P2B] Figures in {FIG}")


if __name__ == "__main__":
    main()
