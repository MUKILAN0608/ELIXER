"""Trajectory-level failure analysis with representative episode archetypes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from config.experiment import ELIXIRConfig
from experiments.analysis.failure_analysis import classify_failure
from experiments.study_utils import experiment_output_dir, save_study_artifacts
from rl.algorithms.fair_baseline_trainer import ROOT


def _collect_trajectory_episode(env_factory, policy, seed: int, max_steps: int) -> Dict[str, Any]:
    """Run one episode recording step-level trajectory."""
    env = env_factory()
    obs, _ = env.reset(seed=seed)
    if hasattr(policy, "reset"):
        policy.reset()

    trajectory: List[Dict] = []
    done = False
    step = 0
    total_reward = 0.0

    while not done and step < max_steps:
        proposed, _ = policy.predict(obs, deterministic=True)
        next_obs, reward, terminated, truncated, info = env.step(int(proposed))
        executed = info.get("action_executed", proposed)
        trajectory.append({
            "step": step,
            "observation_summary": {
                "bp": float(obs[0]) if len(obs) >= 12 else float(obs[-12]),
                "lactate": float(obs[3]) if len(obs) >= 12 else float(obs[-9]),
                "mortality_risk": float(obs[11]) if len(obs) >= 12 else float(obs[-1]),
            },
            "action_proposed": int(proposed),
            "action_executed": int(executed),
            "safety_override": int(proposed) != int(executed),
            "resource_blocked": bool(info.get("resource_blocked")),
            "reward": float(reward),
        })
        total_reward += reward
        obs = next_obs
        step += 1
        done = terminated or truncated

    died = bool(info.get("died", terminated))
    ep_summary = {
        "died": died,
        "survival_steps": step,
        "total_reward": total_reward,
        "mean_mortality": float(info.get("mortality_risk", 0)),
        "constraint_violations": sum(1 for t in trajectory if t["safety_override"]),
        "resource_blocked_actions": sum(1 for t in trajectory if t["resource_blocked"]),
        "safety_interventions": sum(1 for t in trajectory if t["safety_override"]),
    }
    ep_summary["failure_class"] = classify_failure(ep_summary)
    return {"summary": ep_summary, "trajectory": trajectory}


def run_trajectory_failure_analysis(config: ELIXIRConfig) -> Dict[str, Any]:
    from experiments.benchmark import RuleBasedPolicy
    from experiments.env_factory import make_env_factory
    from experiments.study_utils import load_trained_policy, run_benchmark_for_config

    archetypes = config.logging.get("archetypes") or [
        "successful",
        "resource_exhaustion",
        "partial_observation",
        "safety_intervention",
        "distribution_shift",
        "scenario_shift",
    ]

    cfg_success = ELIXIRConfig(**config.to_dict())
    cfg_success.resource_regime = "R0"
    cfg_success.observation_constraints = {"enabled": False}

    cfg_resource = ELIXIRConfig(**config.to_dict())
    cfg_resource.resource_regime = "R2"
    cfg_resource.observation_constraints = {"enabled": False}

    cfg_partial = ELIXIRConfig(**config.to_dict())
    cfg_partial.resource_regime = "R0"
    cfg_partial.observation_availability = 0.25
    cfg_partial.observation_constraints = {
        "enabled": True, "availability": 0.25, "mask_mode": "derived", "mask_fill": "unknown",
    }

    cfg_shift = ELIXIRConfig(**config.to_dict())
    cfg_shift.phenotype_preset = "elderly_frail"

    cfg_scenario = ELIXIRConfig(**config.to_dict())
    cfg_scenario.scenario = "septic_complications"

    cases = {
        "successful": (cfg_success, "adaptive_safe_ppo", 42),
        "resource_exhaustion": (cfg_resource, "adaptive_safe_ppo", 123),
        "partial_observation": (cfg_partial, "adaptive_safe_ppo", 2026),
        "safety_intervention": (cfg_success, "adaptive_safe_ppo", 3407),
        "distribution_shift": (cfg_shift, "adaptive_safe_ppo", 7777),
        "scenario_shift": (cfg_scenario, "rule_based", 42),
    }

    records: Dict[str, Any] = {}
    for archetype in archetypes:
        if archetype not in cases:
            continue
        cfg, policy_name, seed = cases[archetype]
        if policy_name == "rule_based":
            policy = RuleBasedPolicy()
            env_factory = make_env_factory(cfg, stack_transformer_history=False)
        else:
            trained = load_trained_policy(cfg)
            if trained is None:
                records[archetype] = {"error": "checkpoint not found"}
                continue
            policy = trained
            env_factory = make_env_factory(cfg, stack_transformer_history=True)

        ep = _collect_trajectory_episode(env_factory, policy, seed, cfg.max_steps)
        records[archetype] = {
            "seed": seed,
            "policy": policy_name,
            "config": {
                "resource_regime": cfg.resource_regime,
                "observation_availability": cfg.observation_availability,
                "phenotype": cfg.phenotype_preset,
                "scenario": cfg.scenario,
            },
            **ep,
        }

    output_dir = experiment_output_dir(config, "trajectory_failure_analysis")
    save_study_artifacts(output_dir, config, {"archetypes": records})
    _write_failure_md(records)
    _plot_trajectories(records, output_dir / "figures")
    return {"output_dir": str(output_dir), "archetypes": records}


def _write_failure_md(records: Dict) -> None:
    lines = [
        "# Failure Analysis — Trajectory Archetypes",
        "",
        "> Explains **why** models fail, not just that they fail. Simulation-only.",
        "",
    ]
    explanations = {
        "successful": "Policy maintains hemodynamics within safe bounds; low organ damage trajectory.",
        "resource_exhaustion": "Blood/fluid budgets depleted; actions blocked → passive deterioration.",
        "partial_observation": "Derived vitals masked; policy acts on stale/belief state → delayed response.",
        "safety_intervention": "Proposed aggressive action overridden; safety preserves stability at cost of speed.",
        "distribution_shift": "Elderly frail phenotype shifts physiology; policy trained on mixed phenotypes underperforms.",
        "scenario_shift": "Septic complications scenario exceeds heuristic protocol assumptions.",
    }
    for archetype, data in records.items():
        if "error" in data:
            lines.append(f"## {archetype}\n\nError: {data['error']}\n")
            continue
        s = data["summary"]
        lines += [
            f"## {archetype.replace('_', ' ').title()}",
            "",
            f"**Outcome:** {'DEATH' if s['died'] else 'SURVIVAL'} at step {s['survival_steps']}",
            f"**Failure class:** {s.get('failure_class', 'unknown')}",
            f"**Why:** {explanations.get(archetype, 'See trajectory.')}",
            "",
            f"- Safety overrides: {s.get('safety_interventions', 0)}",
            f"- Resource blocks: {s.get('resource_blocked_actions', 0)}",
            f"- Trajectory length: {len(data.get('trajectory', []))} steps",
            "",
        ]
    (ROOT / "docs" / "FAILURE_ANALYSIS.md").write_text("\n".join(lines), encoding="utf-8")


def _plot_trajectories(records: Dict, fig_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig_dir.mkdir(parents=True, exist_ok=True)
    pub_dir = ROOT / "publication" / "figures"
    pub_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes = axes.flatten()
    for idx, (name, data) in enumerate(records.items()):
        if idx >= 6 or "trajectory" not in data:
            continue
        traj = data["trajectory"]
        steps = [t["step"] for t in traj]
        risk = [t["observation_summary"]["mortality_risk"] for t in traj]
        axes[idx].plot(steps, risk, label="mortality_risk")
        overrides = [t["step"] for t in traj if t["safety_override"]]
        if overrides:
            axes[idx].scatter(overrides, [risk[t["step"]] for t in traj if t["safety_override"]],
                              color="red", s=10, label="safety override")
        axes[idx].set_title(name.replace("_", " "))
        axes[idx].set_xlabel("step")
        axes[idx].set_ylabel("mortality_risk")
    fig.suptitle("Representative failure trajectories")
    fig.tight_layout()
    fig.savefig(pub_dir / "failure_trajectories.png", dpi=150)
    plt.close(fig)
