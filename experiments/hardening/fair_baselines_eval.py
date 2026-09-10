"""Evaluate fairly trained RL baselines under canonical protocol."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.experiment import ELIXIRConfig
from experiments.analysis.stats import fisher_test_with_direction, format_p_value, wilson_ci
from experiments.study_utils import (
    experiment_output_dir,
    run_benchmark_for_config,
    save_study_artifacts,
    _apply_checkpoint_to_config,
)
from rl.algorithms.fair_baseline_trainer import (
    CANONICAL_SEEDS,
    ensure_pretrained_registrations,
    load_fair_baseline_policy,
    load_manifest,
    ROOT,
)


def _load_sb3_as_policy(model):
    class _Wrapper:
        def predict(self, state, deterministic=True):
            action, _ = model.predict(state, deterministic=deterministic)
            return int(action), None
    return _Wrapper()


def run_fair_rl_baselines_eval(config: ELIXIRConfig) -> Dict[str, Any]:
    ensure_pretrained_registrations()
    seeds = config.seeds or CANONICAL_SEEDS
    episodes = config.benchmark_episodes
    conditions = config.logging.get("conditions") or [
        {"name": "R0_full", "resource_regime": "R0", "observation_availability": 1.0},
    ]

    manifest = load_manifest()
    policy_specs = config.logging.get("policies") or [
        {"id": "rule_based", "type": "builtin", "label": "Heuristic"},
        {"id": "fair_ppo", "type": "fair", "label": "PPO (trained)"},
        {"id": "fair_dqn", "type": "fair", "label": "DQN (trained)"},
        {"id": "safe_ppo", "type": "checkpoint", "label": "Safe PPO",
         "checkpoint": "models/mortality_focus/checkpoints/adaptive_safe_ppo_250000_steps.zip"},
        {"id": "rc_safe_ppo", "type": "checkpoint", "label": "RC-Safe-PPO",
         "checkpoint": "models/resource_aware_mixed/adaptive_safe_ppo.zip"},
    ]

    all_rows: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {}

    for cond in conditions:
        cname = cond["name"]
        avail = float(cond.get("observation_availability", 1.0))
        cond_summary: Dict[str, Any] = {}

        for seed in seeds:
            base_cfg = ELIXIRConfig(**config.to_dict())
            base_cfg.seed = int(seed)
            base_cfg.benchmark_episodes = episodes
            base_cfg.resource_regime = cond.get("resource_regime", "R0")
            base_cfg.observation_availability = avail
            base_cfg.observation_constraints = {
                "enabled": avail < 1.0,
                "availability": avail,
                "mask_mode": "derived",
                "mask_fill": "unknown",
            }

            for spec in policy_specs:
                pid = spec["id"]
                label = spec.get("label", pid)
                ptype = spec.get("type", "builtin")

                if ptype == "builtin":
                    results = run_benchmark_for_config(
                        base_cfg, policies=[pid], include_trained=False,
                    )
                elif ptype == "fair":
                    try:
                        model = load_fair_baseline_policy(pid)
                        policy = _load_sb3_as_policy(model)
                        from experiments.benchmark import BenchmarkSuite
                        from experiments.env_factory import make_env_factory
                        suite = BenchmarkSuite(
                            env_factory=make_env_factory(base_cfg, stack_transformer_history=False),
                            n_episodes=episodes,
                            max_steps=base_cfg.max_steps,
                            use_safety=True,
                            seed=int(seed),
                        )
                        results = {pid: suite._evaluate_policy(policy, pid)}
                    except FileNotFoundError as exc:
                        cond_summary.setdefault(pid, {"error": str(exc)})
                        continue
                elif ptype == "checkpoint":
                    ckpt = spec["checkpoint"]
                    if not (ROOT / ckpt).exists():
                        cond_summary.setdefault(pid, {"error": f"missing {ckpt}"})
                        continue
                    cfg_m = _apply_checkpoint_to_config(base_cfg, ckpt)
                    cfg_m.checkpoint_path = ckpt
                    cfg_m.logging = dict(cfg_m.logging)
                    cfg_m.logging["benchmark_checkpoint"] = ckpt
                    results = run_benchmark_for_config(
                        cfg_m, policies=["adaptive_safe_ppo"], include_trained=True,
                    )
                    pid = spec["id"]
                    if "adaptive_safe_ppo" in results:
                        results = {pid: results["adaptive_safe_ppo"]}
                else:
                    continue

                if pid not in results:
                    continue
                metrics = results[pid].metrics
                row = {
                    "condition": cname,
                    "policy": label,
                    "policy_id": pid,
                    "seed": seed,
                    "episodes": episodes,
                    "mortality": metrics.get("mortality_rate"),
                    "survival_time": metrics.get("survival_time"),
                    "safety_violations": metrics.get("constraint_violations"),
                    "safety_interventions": metrics.get("safety_interventions"),
                    "resource_blocked": metrics.get("resource_blocked_actions"),
                    "blood_usage": metrics.get("blood_usage"),
                }
                all_rows.append(row)
                cond_summary.setdefault(pid, {"by_seed": {}})["by_seed"][seed] = metrics

        # Aggregate across seeds
        for pid, block in cond_summary.items():
            if "by_seed" not in block:
                continue
            morts = [m["mortality_rate"] for m in block["by_seed"].values()]
            import numpy as np
            block["mortality_mean"] = float(np.mean(morts))
            block["mortality_std"] = float(np.std(morts, ddof=1)) if len(morts) > 1 else 0.0
            deaths = sum(int(m["mortality_rate"] * episodes) for m in block["by_seed"].values())
            total_eps = episodes * len(block["by_seed"])
            lo, hi = wilson_ci(deaths, total_eps)
            block["wilson_ci"] = {"lo": lo, "hi": hi}

        if "rule_based" in cond_summary and "rc_safe_ppo" in cond_summary:
            rb = cond_summary["rule_based"].get("by_seed", {})
            rc = cond_summary["rc_safe_ppo"].get("by_seed", {})
            if rb and rc:
                rc_deaths = sum(int(m["mortality_rate"] * episodes) for m in rc.values())
                rc_total = episodes * len(rc)
                rb_deaths = sum(int(m["mortality_rate"] * episodes) for m in rb.values())
                rb_total = episodes * len(rb)
                fisher = fisher_test_with_direction(rc_deaths, rc_total, rb_deaths, rb_total)
                cond_summary["rc_vs_heuristic"] = {
                    "p_fmt": fisher["p_value_formatted"],
                    "delta_pp": fisher["effect_pp"],
                }

        summary[cname] = cond_summary

    output_dir = experiment_output_dir(config, "fair_rl_baselines")
    save_study_artifacts(output_dir, config, {"summary": summary, "rows": all_rows})

    csv_path = ROOT / "results" / "fair_rl_baselines.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if all_rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    _write_fair_baselines_md(summary, manifest, all_rows)
    return {"output_dir": str(output_dir), "summary": summary, "csv": str(csv_path)}


def _write_fair_baselines_md(summary: Dict, manifest: List[Dict], rows: List[Dict]) -> None:
    lines = [
        "# Fair RL Baselines",
        "",
        "> Simulation-only. All baselines trained/evaluated under matched protocol where possible.",
        "",
        "## Training manifest",
        "",
        "| Policy | Algorithm | Steps | Checkpoint | Obs dim | Curriculum |",
        "|:-------|:----------|------:|:-----------|--------:|:-----------|",
    ]
    for m in manifest:
        lines.append(
            f"| {m['policy_id']} | {m['algorithm']} | {m['total_timesteps']:,} | "
            f"`{m['checkpoint']}` | {m['observation_dim']} | {m.get('resource_curriculum') or 'none'} |"
        )

    lines += [
        "",
        "## SAC exclusion",
        "",
        "SAC was **not** included: Stable-Baselines3 SAC requires a continuous Box action space;",
        "TraumaEnv uses `Discrete(6)`. QR-DQN was not implemented within study scope.",
        "",
        "## Constrained RL baseline",
        "",
        "CPO and standalone Lagrangian PPO were **not** included. SB3 has no validated CPO;",
        "Adaptive Safe PPO already integrates safety penalties in the learning loop (see",
        "`docs/CONSTRAINED_RL_BASELINE.md`). A separate constrained-RL baseline could not be",
        "validated within scope without risking an incorrect implementation.",
        "",
        "## Evaluation (canonical R0 full obs)",
        "",
    ]
    r0 = summary.get("R0_full", {})
    if r0:
        lines.append("| Policy | Mean mortality | ± SD | Wilson CI |")
        lines.append("|:-------|---------------:|-----:|:----------|")
        for pid, block in r0.items():
            if pid == "rc_vs_heuristic" or "mortality_mean" not in block:
                continue
            ci = block.get("wilson_ci", {})
            lines.append(
                f"| {pid} | {block['mortality_mean']:.1%} | {block['mortality_std']:.1%} | "
                f"[{ci.get('lo', 0):.1%}, {ci.get('hi', 0):.1%}] |"
            )
        comp = r0.get("rc_vs_heuristic")
        if comp:
            lines.append(f"\nRC-Safe-PPO vs heuristic: {comp['p_fmt']}, Δ={comp['delta_pp']:+.1f} pp\n")

    lines += [
        "",
        "## Observation-space note",
        "",
        "- **PPO/DQN (fair):** 12-dim clinical state, no transformer stacking.",
        "- **Safe PPO / RC-Safe-PPO:** 48-dim stacked history (seq_len=4) — same as primary paper models.",
        "",
        "Regenerate: `python -m experiments.run_experiment --config config/experiments/fair_rl_baselines.yaml`",
    ]
    (ROOT / "docs" / "FAIR_RL_BASELINES.md").write_text("\n".join(lines), encoding="utf-8")
