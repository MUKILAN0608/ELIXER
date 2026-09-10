#!/usr/bin/env python3
"""Regenerate NEURIPS_MAIN_TRACK.md from existing summary.json (no re-run)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.studies import _write_main_track_summary_md


def main():
    run_dir = sorted(
        (ROOT / "results").glob("neurips_main_track_*"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not run_dir:
        print("[ELIXIR] No neurips_main_track results found")
        return
    latest = run_dir[0]
    summary_path = latest / "summary.json"
    if not summary_path.exists():
        print(f"[ELIXIR] Missing {summary_path}")
        return
    with open(summary_path, encoding="utf-8") as f:
        data = json.load(f)
    stats = {}
    stats_path = latest / "comparison.json"
    # statistics may be embedded in summary artifact — rebuild from summary if needed
    artifact = latest / "summary.json"
    full = json.loads(artifact.read_text(encoding="utf-8"))
    # Re-read saved statistics from metadata run — check parent save
    from experiments.analysis.stats import fisher_test_with_direction

    for cname, cdata in full.items():
        if not isinstance(cdata, dict):
            continue
        by_seed = cdata.get("by_seed", {})
        for model_key in ("rc_safe_ppo", "main_track_rc"):
            pk_deaths = sum(
                by_seed.get(str(s), {}).get(model_key, {}).get("deaths", 0)
                for s in by_seed
            )
            n = len(by_seed)
            if n == 0:
                continue
            episodes = 50  # canonical
            pk_total = episodes * n
            rb_deaths = sum(
                by_seed.get(str(s), {}).get("rule_based", {}).get("deaths", 0)
                for s in by_seed
            )
            rb_total = episodes * n
            if pk_deaths == 0 and rb_deaths == 0:
                continue
            ft = fisher_test_with_direction(pk_deaths, pk_total, rb_deaths, rb_total)
            stats[f"{cname}/{model_key}"] = {
                "vs_heuristic_p": ft["p_value"],
                "vs_heuristic_p_fmt": ft["p_value_formatted"],
                "significant_005": ft["significant_005"],
                "model_better_than_heuristic": ft["a_better_than_b"],
                "effect_pp": ft["effect_pp"],
            }

    _write_main_track_summary_md(latest, full, stats)
    print(f"[ELIXIR] Regenerated {latest / 'NEURIPS_MAIN_TRACK.md'}")


if __name__ == "__main__":
    main()
