"""Research study implementations for ELIXIR NeurIPS-grade evaluation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from config.experiment import ELIXIRConfig
from experiments.benchmark import BenchmarkResult
from experiments.analysis.counterfactual_study import run_counterfactual_study
from experiments.analysis.failure_analysis import run_failure_analysis
from experiments.analysis.pareto_analysis import run_pareto_analysis
from experiments.study_utils import (
    aggregate_multiseed,
    experiment_output_dir,
    export_publication_copy,
    run_benchmark_for_config,
    save_study_artifacts,
    _apply_checkpoint_to_config,
)
from publication.reporter import PublicationReporter
from simulator.scenarios import SCENARIO_CONFIG


DEFAULT_POLICIES = [
    "random",
    "rule_based",
    "expert",
    "ppo",
    "dqn",
    "adaptive_safe_ppo",
]


def _results_to_summary(results: Dict[str, BenchmarkResult]) -> Dict[str, Dict[str, float]]:
    return {name: r.metrics for name, r in results.items()}


def _results_to_ci(results: Dict[str, BenchmarkResult]) -> Dict[str, Any]:
    return {name: r.confidence_intervals for name, r in results.items()}


def run_resource_study(config: ELIXIRConfig) -> Dict[str, Any]:
    regimes = config.logging.get("regimes") or ["R0", "R1", "R2"]
    policies = config.policies or DEFAULT_POLICIES
    all_results: Dict[str, Any] = {}

    for regime in regimes:
        regime_cfg = ELIXIRConfig(**config.to_dict())
        regime_cfg.resource_regime = regime
        results = run_benchmark_for_config(regime_cfg, policies=policies)
        all_results[regime] = {
            "summary": _results_to_summary(results),
            "confidence_intervals": _results_to_ci(results),
        }

    output_dir = experiment_output_dir(config, "resource_constraints")
    payload = {"regimes": all_results, "summary": all_results}
    save_study_artifacts(output_dir, config, {"summary": all_results})
    first_key = next(iter(all_results))
    first_summary = all_results[first_key].get("summary", {})
    export_publication_copy(output_dir, "resource_constraints", first_summary)
    if first_summary:
        PublicationReporter(output_dir=str(output_dir / "figures")).plot_benchmark_comparison(
            first_summary, metric="mortality_rate"
        )
    return {"output_dir": str(output_dir), "results": all_results}


def run_observation_study(config: ELIXIRConfig) -> Dict[str, Any]:
    availabilities = config.logging.get("availabilities") or [1.0, 0.75, 0.5, 0.25]
    policies = config.policies or ["ppo", "adaptive_safe_ppo"]
    all_results: Dict[str, Any] = {}
    baseline_mortality: Optional[float] = None

    for availability in availabilities:
        obs_cfg = ELIXIRConfig(**config.to_dict())
        obs_cfg.observation_availability = availability
        results = run_benchmark_for_config(obs_cfg, policies=policies)
        summary = _results_to_summary(results)
        if availability >= 1.0 and "adaptive_safe_ppo" in summary:
            baseline_mortality = summary["adaptive_safe_ppo"]["mortality_rate"]

        degradation = {}
        if baseline_mortality is not None:
            for policy, metrics in summary.items():
                degradation[policy] = {
                    "mortality_delta": metrics["mortality_rate"] - baseline_mortality,
                    "relative_mortality_increase": (
                        (metrics["mortality_rate"] - baseline_mortality) / baseline_mortality
                        if baseline_mortality > 0
                        else metrics["mortality_rate"]
                    ),
                }

        all_results[str(availability)] = {
            "summary": summary,
            "confidence_intervals": _results_to_ci(results),
            "degradation_vs_full_obs": degradation,
        }

    output_dir = experiment_output_dir(config, "observation_constraints")
    save_study_artifacts(output_dir, config, {"summary": all_results})
    export_publication_copy(
        output_dir,
        "observation_constraints",
        all_results.get("1.0", all_results.get("1", {})).get("summary", {}),
    )
    return {"output_dir": str(output_dir), "results": all_results}


def run_safety_ablation(config: ELIXIRConfig) -> Dict[str, Any]:
    """A–D safety controller ablation per research protocol."""
    modes = {
        "A": {"policies": ["ppo"], "use_safety": False, "include_trained": False},
        "B": {"policies": ["ppo"], "use_safety": True, "include_trained": False},
        "C": {"policies": ["adaptive_safe_ppo"], "use_safety": False, "include_trained": True},
        "D": {"policies": ["adaptive_safe_ppo"], "use_safety": True, "include_trained": True},
    }
    selected = config.logging.get("modes") or list(modes.keys())
    all_results: Dict[str, Any] = {}

    for mode in selected:
        if mode not in modes:
            continue
        spec = modes[mode]
        results = run_benchmark_for_config(
            config,
            policies=spec["policies"],
            use_safety=spec["use_safety"],
            include_trained=spec["include_trained"],
        )
        all_results[mode] = {
            "description": {
                "A": "PPO without safety controller",
                "B": "PPO + hierarchical safety controller",
                "C": "Adaptive Safe PPO without external safety at eval",
                "D": "Adaptive Safe PPO + hierarchical safety controller",
            }[mode],
            "summary": _results_to_summary(results),
            "confidence_intervals": _results_to_ci(results),
        }

    output_dir = experiment_output_dir(config, "safety_ablation")
    save_study_artifacts(output_dir, config, {"summary": all_results})
    export_publication_copy(output_dir, "safety_ablation", all_results.get("D", {}).get("summary", {}))
    return {"output_dir": str(output_dir), "results": all_results}


def run_component_ablation(config: ELIXIRConfig) -> Dict[str, Any]:
    """Compare classical, transformer, neuro-symbolic, and quantum variants."""
    variants = config.logging.get("variants") or {
        "ppo_baseline": {"checkpoint_path": None, "policies": ["ppo"]},
        "classical_safe_ppo": {
            "checkpoint_path": config.logging.get("classical_checkpoint"),
            "policies": ["adaptive_safe_ppo"],
        },
        "quantum_hybrid": {
            "checkpoint_path": config.logging.get("quantum_checkpoint"),
            "policies": ["adaptive_safe_ppo"],
        },
        "full_hybrid": {
            "checkpoint_path": config.logging.get("hybrid_checkpoint"),
            "policies": ["adaptive_safe_ppo"],
        },
    }
    all_results: Dict[str, Any] = {}

    for variant_name, spec in variants.items():
        variant_cfg = ELIXIRConfig(**config.to_dict())
        ckpt = spec.get("checkpoint_path")
        if ckpt:
            variant_cfg.checkpoint_path = ckpt
            variant_cfg.logging = dict(variant_cfg.logging)
            variant_cfg.logging["benchmark_checkpoint"] = ckpt
            variant_cfg = _apply_checkpoint_to_config(variant_cfg, ckpt)
        elif "quantum" in variant_name:
            variant_cfg.use_quantum = True
            variant_cfg.use_transformer = True
        elif "hybrid" in variant_name or "full" in variant_name:
            variant_cfg.use_quantum = True
            variant_cfg.use_neuro_symbolic = True
            variant_cfg.use_transformer = True
        results = run_benchmark_for_config(
            variant_cfg,
            policies=spec.get("policies", ["adaptive_safe_ppo"]),
            include_trained=bool(ckpt),
        )
        all_results[variant_name] = _results_to_summary(results)

    output_dir = experiment_output_dir(config, "component_ablation")
    save_study_artifacts(output_dir, config, {"summary": all_results})
    export_publication_copy(output_dir, "component_ablation", all_results)
    return {"output_dir": str(output_dir), "results": all_results}


def run_distribution_shift(config: ELIXIRConfig) -> Dict[str, Any]:
    train_phenotypes = config.train_phenotypes or ["young_healthy"]
    test_phenotypes = config.test_phenotypes or [
        "elderly_frail",
        "cardiac_limited",
        "bleeder",
        "respiratory_compromised",
        "renal_insufficient",
    ]
    policies = config.policies or ["adaptive_safe_ppo", "rule_based", "random"]
    all_results: Dict[str, Any] = {"train": {}, "test": {}}

    for phenotype in train_phenotypes:
        results = run_benchmark_for_config(config, policies=policies, phenotype_preset=phenotype)
        all_results["train"][phenotype] = _results_to_summary(results)

    for phenotype in test_phenotypes:
        results = run_benchmark_for_config(config, policies=policies, phenotype_preset=phenotype)
        all_results["test"][phenotype] = _results_to_summary(results)

    output_dir = experiment_output_dir(config, "distribution_shift")
    save_study_artifacts(output_dir, config, {"summary": all_results})
    export_publication_copy(output_dir, "distribution_shift", all_results.get("test", {}))
    return {"output_dir": str(output_dir), "results": all_results}


def run_multiseed_study(config: ELIXIRConfig) -> Dict[str, Any]:
    seeds = config.seeds or [42, 123, 2026, 3407, 7777]
    policies = config.policies or ["adaptive_safe_ppo", "random", "rule_based"]
    results_by_seed: Dict[int, Dict[str, BenchmarkResult]] = {}

    for seed in seeds:
        seed_cfg = ELIXIRConfig(**config.to_dict())
        seed_cfg.seed = int(seed)
        results_by_seed[int(seed)] = run_benchmark_for_config(seed_cfg, policies=policies)

    aggregated = aggregate_multiseed(results_by_seed)
    flat_summary = {
        policy: {metric: stats["mean"] for metric, stats in metrics.items()}
        for policy, metrics in aggregated.items()
    }

    output_dir = experiment_output_dir(config, "multiseed")
    save_study_artifacts(
        output_dir,
        config,
        {"summary": flat_summary, "multiseed_stats": aggregated},
        metadata_extra={"seeds": seeds},
    )
    export_publication_copy(output_dir, "multiseed_results", flat_summary)
    return {
        "output_dir": str(output_dir),
        "results": aggregated,
        "summary": flat_summary,
    }


def run_observation_delay_study(config: ELIXIRConfig) -> Dict[str, Any]:
    """Observation delay sweep (0/1/2/4/8 steps) at fixed availability."""
    delays = config.logging.get("delays") or [0, 1, 2, 4, 8]
    availability = float(config.logging.get("fixed_availability", 1.0))
    policies = config.policies or ["adaptive_safe_ppo", "rule_based", "belief_heuristic"]
    all_results: Dict[str, Any] = {}

    for delay in delays:
        delay_cfg = ELIXIRConfig(**config.to_dict())
        delay_cfg.observation_constraints = {
            "enabled": True,
            "availability": availability,
            "delay_steps": int(delay),
            "mask_mode": config.observation_constraints.get("mask_mode", "derived"),
            "mask_fill": config.observation_constraints.get("mask_fill", "unknown"),
        }
        results = run_benchmark_for_config(delay_cfg, policies=policies)
        all_results[str(delay)] = {
            "summary": _results_to_summary(results),
            "confidence_intervals": _results_to_ci(results),
        }

    output_dir = experiment_output_dir(config, "observation_delay")
    save_study_artifacts(output_dir, config, {"summary": all_results})
    export_publication_copy(
        output_dir,
        "observation_delay",
        all_results.get("0", {}).get("summary", {}),
    )
    return {"output_dir": str(output_dir), "results": all_results}


def run_observation_mask_validation(config: ELIXIRConfig) -> Dict[str, Any]:
    """Compare random vs physiological vs derived masking at fixed availability."""
    modes = config.logging.get("mask_modes") or ["random", "physiological", "derived"]
    availability = float(config.logging.get("fixed_availability", 0.5))
    policies = config.policies or ["adaptive_safe_ppo"]
    all_results: Dict[str, Any] = {}

    for mode in modes:
        mode_cfg = ELIXIRConfig(**config.to_dict())
        mode_cfg.observation_constraints = {
            "enabled": True,
            "availability": availability,
            "delay_steps": 0,
            "mask_mode": mode,
            "mask_fill": "unknown",
        }
        results = run_benchmark_for_config(mode_cfg, policies=policies)
        all_results[mode] = {
            "summary": _results_to_summary(results),
            "confidence_intervals": _results_to_ci(results),
        }

    output_dir = experiment_output_dir(config, "observation_mask_validation")
    save_study_artifacts(output_dir, config, {"summary": all_results})
    return {"output_dir": str(output_dir), "results": all_results}


def run_cross_scenario_study(config: ELIXIRConfig) -> Dict[str, Any]:
    """Train-scenario vs held-out test-scenario generalization."""
    train_scenarios = config.logging.get("train_scenarios") or [
        "mild_trauma", "moderate_trauma", "severe_trauma",
    ]
    test_scenarios = config.logging.get("test_scenarios") or [
        "massive_hemorrhage", "septic_complications", "polytrauma",
    ]
    policies = config.policies or ["adaptive_safe_ppo", "rule_based", "random"]
    all_results: Dict[str, Any] = {"train": {}, "test": {}}

    for scenario in train_scenarios:
        if scenario not in SCENARIO_CONFIG:
            continue
        results = run_benchmark_for_config(config, policies=policies, scenario=scenario)
        all_results["train"][scenario] = _results_to_summary(results)

    for scenario in test_scenarios:
        if scenario not in SCENARIO_CONFIG:
            continue
        results = run_benchmark_for_config(config, policies=policies, scenario=scenario)
        all_results["test"][scenario] = _results_to_summary(results)

    output_dir = experiment_output_dir(config, "cross_scenario")
    save_study_artifacts(output_dir, config, {"summary": all_results})
    export_publication_copy(output_dir, "cross_scenario", all_results.get("test", {}))
    return {"output_dir": str(output_dir), "results": all_results}


def run_resource_aware_eval(config: ELIXIRConfig) -> Dict[str, Any]:
    """Compare Model A/B/C checkpoints across resource regimes (Phase E)."""
    from pathlib import Path

    models = config.logging.get("models") or {
        "model_a_full_resource": (
            "models/mortality_focus/checkpoints/adaptive_safe_ppo_250000_steps.zip"
        ),
        "model_b_mixed_resource": "models/resource_aware_mixed/adaptive_safe_ppo.zip",
        "model_c_severe_resource": "models/resource_aware_severe/adaptive_safe_ppo.zip",
    }
    regimes = config.logging.get("regimes") or ["R0", "R1", "R2"]
    all_results: Dict[str, Any] = {}

    for model_name, ckpt_path in models.items():
        if not Path(ckpt_path).exists():
            all_results[model_name] = {
                "skipped": True,
                "reason": f"checkpoint not found: {ckpt_path}",
            }
            continue
        regime_results: Dict[str, Any] = {}
        for regime in regimes:
            regime_cfg = ELIXIRConfig(**config.to_dict())
            regime_cfg.resource_regime = regime
            regime_cfg.checkpoint_path = ckpt_path
            regime_cfg.logging = dict(regime_cfg.logging)
            regime_cfg.logging["benchmark_checkpoint"] = ckpt_path
            results = run_benchmark_for_config(
                regime_cfg, policies=["adaptive_safe_ppo"],
            )
            regime_results[regime] = _results_to_summary(results)
        all_results[model_name] = regime_results

    output_dir = experiment_output_dir(config, "resource_aware_eval")
    save_study_artifacts(output_dir, config, {"summary": all_results})
    return {"output_dir": str(output_dir), "results": all_results}


def run_reward_ablation(config: ELIXIRConfig) -> Dict[str, Any]:
    """Reward component decomposition + reward-mode env comparison."""
    import numpy as np
    from rl.reward import compute_reward_decomposition
    from experiments.env_factory import make_env_factory
    from experiments.study_utils import load_trained_policy
    from safety.hierarchical import HierarchicalSafetyController

    trained_results = run_benchmark_for_config(config, policies=["adaptive_safe_ppo"])
    asp_result = trained_results.get("adaptive_safe_ppo")
    policy = load_trained_policy(config)
    decomposition_totals: Dict[str, float] = {}

    if policy is not None:
        env_factory = make_env_factory(config, stack_transformer_history=True)
        safety = HierarchicalSafetyController()
        rng = np.random.default_rng(config.seed)
        n_ep = min(config.benchmark_episodes, 30)

        for _ in range(n_ep):
            env = env_factory()
            state, _ = env.reset(seed=int(rng.integers(0, 2**31)))
            safety.reset()
            done = False
            step = 0
            while not done and step < config.max_steps:
                clinical = state[-12:] if len(state) > 12 else state
                action, _ = policy.predict(state)
                action, _ = safety.enforce_safety(int(action), clinical)
                decomp = compute_reward_decomposition(
                    clinical, action=int(action), step=step + 1, max_steps=config.max_steps,
                )
                for key, val in decomp.items():
                    decomposition_totals[key] = decomposition_totals.get(key, 0.0) + float(val)
                state, _, term, trunc, _ = env.step(action)
                step += 1
                done = term or trunc

    mean_decomp = {
        k: v / max(1, min(config.benchmark_episodes, 30) * 20)
        for k, v in decomposition_totals.items()
    }

    mode_comparison: Dict[str, Any] = {}
    for mode in config.logging.get("reward_modes") or ["full", "survival_only", "sparse", "no_shaping"]:
        mode_cfg = ELIXIRConfig(**config.to_dict())
        mode_cfg.reward_mode = mode
        results = run_benchmark_for_config(mode_cfg, policies=["rule_based"], include_trained=False)
        mode_comparison[mode] = _results_to_summary(results)

    summary = {
        "mean_reward_decomposition": mean_decomp,
        "asp_mortality": asp_result.metrics["mortality_rate"] if asp_result else None,
        "reward_mode_comparison_rule_based": mode_comparison,
        "note": "Mortality is simulator-defined; reward modes affect logged reward only unless retraining.",
    }
    output_dir = experiment_output_dir(config, "reward_ablation")
    save_study_artifacts(output_dir, config, {"summary": summary})
    return {"output_dir": str(output_dir), "results": summary}


def run_neurips_primary_benchmark(config: ELIXIRConfig) -> Dict[str, Any]:
    """
    NeurIPS / GlobalSouthAI primary evaluation protocol.

    Evaluates under resource + observation stress (Global South setting):
    - Heuristic baseline
    - Model A (full-resource trained RL)
    - RC-Safe-PPO / Model B (mixed resource curriculum)
    Multiseed with statistical tests vs heuristic.
    """
    from pathlib import Path

    seeds = config.seeds or [42, 123, 2026, 3407, 7777]
    ckpt_a = config.logging.get("model_a_checkpoint") or (
        "models/mortality_focus/checkpoints/adaptive_safe_ppo_250000_steps.zip"
    )
    ckpt_b = config.logging.get("rc_safe_ppo_checkpoint") or (
        "models/resource_aware_mixed/adaptive_safe_ppo.zip"
    )
    conditions = config.logging.get("conditions") or [
        {"name": "R0_full", "regime": "R0", "availability": 1.0},
        {"name": "R1_full", "regime": "R1", "availability": 1.0},
        {"name": "R0_partial", "regime": "R0", "availability": 0.5},
        {"name": "R1_partial", "regime": "R1", "availability": 0.5},
    ]
    policies_baseline = config.policies or ["rule_based", "belief_heuristic"]

    all_results: Dict[str, Any] = {}
    stats_summary: Dict[str, Any] = {}

    for cond in conditions:
        cname = cond["name"]
        regime = cond["regime"]
        availability = float(cond.get("availability", 1.0))
        cond_out: Dict[str, Any] = {"by_seed": {}, "aggregated": {}}

        seed_results: Dict[str, Dict[int, Dict]] = {
            "rule_based": {},
            "belief_heuristic": {},
            "model_a": {},
            "rc_safe_ppo": {},
        }

        for seed in seeds:
            base_cfg = ELIXIRConfig(**config.to_dict())
            base_cfg.seed = int(seed)
            base_cfg.resource_regime = regime
            base_cfg.observation_constraints = {
                "enabled": availability < 1.0,
                "availability": availability,
                "mask_mode": "derived",
                "mask_fill": "unknown",
            }

            bl = run_benchmark_for_config(
                base_cfg, policies=policies_baseline, include_trained=False,
            )
            for p in policies_baseline:
                if p in bl:
                    seed_results[p][int(seed)] = bl[p].metrics
                    seed_results[p][int(seed)]["deaths"] = sum(
                        1 for e in bl[p].raw_episodes if e.get("died")
                    )

            if Path(ckpt_a).exists():
                cfg_a = ELIXIRConfig(**base_cfg.to_dict())
                cfg_a.checkpoint_path = ckpt_a
                cfg_a.logging = dict(cfg_a.logging)
                cfg_a.logging["benchmark_checkpoint"] = ckpt_a
                ra = run_benchmark_for_config(cfg_a, policies=["adaptive_safe_ppo"])
                if "adaptive_safe_ppo" in ra:
                    seed_results["model_a"][int(seed)] = ra["adaptive_safe_ppo"].metrics
                    seed_results["model_a"][int(seed)]["deaths"] = sum(
                        1 for e in ra["adaptive_safe_ppo"].raw_episodes if e.get("died")
                    )

            if Path(ckpt_b).exists():
                cfg_b = ELIXIRConfig(**base_cfg.to_dict())
                cfg_b.checkpoint_path = ckpt_b
                cfg_b.logging = dict(cfg_b.logging)
                cfg_b.logging["benchmark_checkpoint"] = ckpt_b
                rb = run_benchmark_for_config(cfg_b, policies=["adaptive_safe_ppo"])
                if "adaptive_safe_ppo" in rb:
                    seed_results["rc_safe_ppo"][int(seed)] = rb["adaptive_safe_ppo"].metrics
                    seed_results["rc_safe_ppo"][int(seed)]["deaths"] = sum(
                        1 for e in rb["adaptive_safe_ppo"].raw_episodes if e.get("died")
                    )

            cond_out["by_seed"][str(seed)] = {
                p: seed_results[p].get(int(seed), {}) for p in seed_results
            }

        for model, by_seed in seed_results.items():
            if not by_seed:
                continue
            morts = [m["mortality_rate"] for m in by_seed.values()]
            cond_out["aggregated"][model] = {
                "mortality_mean": float(sum(morts) / len(morts)),
                "mortality_std": float(np_std(morts)),
                "n_seeds": len(morts),
            }

        # RC-Safe-PPO vs heuristic: Fisher exact on pooled episodes
        if seed_results["rc_safe_ppo"] and seed_results["rule_based"]:
            rc_deaths = sum(m.get("deaths", 0) for m in seed_results["rc_safe_ppo"].values())
            rc_total = sum(
                config.benchmark_episodes for _ in seed_results["rc_safe_ppo"]
            )
            rb_deaths = sum(m.get("deaths", 0) for m in seed_results["rule_based"].values())
            rb_total = sum(
                config.benchmark_episodes for _ in seed_results["rule_based"]
            )
            from experiments.analysis.stats import fisher_test_with_direction
            ft = fisher_test_with_direction(rc_deaths, rc_total, rb_deaths, rb_total)
            stats_summary[cname] = {
                "rc_safe_ppo_vs_heuristic_p": ft["p_value"],
                "rc_safe_ppo_vs_heuristic_p_fmt": ft["p_value_formatted"],
                "rc_mortality_mean": cond_out["aggregated"].get("rc_safe_ppo", {}).get("mortality_mean"),
                "heuristic_mortality_mean": cond_out["aggregated"].get("rule_based", {}).get("mortality_mean"),
                "significant_005": ft["significant_005"],
                "rc_better_than_heuristic": ft["a_better_than_b"],
                "effect_pp": ft["effect_pp"],
            }

        all_results[cname] = cond_out

    output_dir = experiment_output_dir(config, "neurips_primary")
    flat_table = {
        f"{c}/{m}": all_results[c]["aggregated"][m]
        for c in all_results
        for m in all_results[c].get("aggregated", {})
    }
    save_study_artifacts(
        output_dir,
        config,
        {"summary": all_results, "statistics": stats_summary, "primary_table": flat_table},
    )

    # Publication figure: mortality by condition
    plot_data = {}
    for cname, data in all_results.items():
        for model, agg in data.get("aggregated", {}).items():
            plot_data[f"{cname}/{model}"] = {"mortality_rate": agg["mortality_mean"]}
    if plot_data:
        pub_dir = output_dir / "figures"
        PublicationReporter(output_dir=str(pub_dir)).plot_benchmark_comparison(
            plot_data, metric="mortality_rate",
        )

    _write_neurips_summary_md(output_dir, all_results, stats_summary)
    return {"output_dir": str(output_dir), "results": all_results, "statistics": stats_summary}


def np_std(values: List[float]) -> float:
    import numpy as np
    if len(values) < 2:
        return 0.0
    return float(np.std(values, ddof=1))


def _write_neurips_summary_md(output_dir, results, stats) -> None:
    lines = [
        "# NeurIPS Primary Benchmark Summary",
        "",
        "> Global South setting: resource regimes + derived partial observability.",
        "",
        "## Aggregated mortality (multiseed mean)",
        "",
        "| Condition | Heuristic | Model A | RC-Safe-PPO |",
        "|:----------|----------:|--------:|------------:|",
    ]
    for cname, data in results.items():
        agg = data.get("aggregated", {})
        h = agg.get("rule_based", {}).get("mortality_mean", float("nan"))
        a = agg.get("model_a", {}).get("mortality_mean", float("nan"))
        r = agg.get("rc_safe_ppo", {}).get("mortality_mean", float("nan"))
        lines.append(f"| {cname} | {h:.1%} | {a:.1%} | {r:.1%} |")
    lines.append("\n## Statistical tests (RC-Safe-PPO vs heuristic)\n")
    for cname, st in stats.items():
        sig = "yes" if st.get("significant_005") else "no"
        better = st.get("rc_better_than_heuristic")
        direction = "RC better" if better else "RC worse" if better is False else "n/a"
        p_fmt = st.get("rc_safe_ppo_vs_heuristic_p_fmt") or f"p={st['rc_safe_ppo_vs_heuristic_p']:.4f}"
        lines.append(
            f"- **{cname}**: {p_fmt} (significant={sig}, {direction}, "
            f"Δ={st.get('effect_pp', 0):+.1f}pp)"
        )
    (output_dir / "NEURIPS_PRIMARY.md").write_text("\n".join(lines), encoding="utf-8")


def run_neurips_main_track_benchmark(config: ELIXIRConfig) -> Dict[str, Any]:
    """
    NeurIPS main-track evaluation: primary protocol + RC-Safe-PPO++ (coupled curriculum).

    Adds main-track checkpoint, Wilson CIs, and directional significance vs heuristic.
    """
    from pathlib import Path
    from experiments.analysis.stats import fisher_test_with_direction, wilson_ci

    seeds = config.seeds or [42, 123, 2026, 3407, 7777]
    ckpt_a = config.logging.get("model_a_checkpoint") or (
        "models/mortality_focus/checkpoints/adaptive_safe_ppo_250000_steps.zip"
    )
    ckpt_b = config.logging.get("rc_safe_ppo_checkpoint") or (
        "models/resource_aware_mixed/adaptive_safe_ppo.zip"
    )
    ckpt_mt = config.logging.get("main_track_checkpoint") or (
        "models/main_track/adaptive_safe_ppo.zip"
    )
    conditions = config.logging.get("conditions") or [
        {"name": "R0_full", "regime": "R0", "availability": 1.0},
        {"name": "R1_full", "regime": "R1", "availability": 1.0},
        {"name": "R0_partial", "regime": "R0", "availability": 0.5},
        {"name": "R1_partial", "regime": "R1", "availability": 0.5},
    ]
    policies_baseline = config.policies or ["rule_based", "belief_heuristic"]

    all_results: Dict[str, Any] = {}
    stats_summary: Dict[str, Any] = {}

    model_keys = [
        ("model_a", ckpt_a),
        ("rc_safe_ppo", ckpt_b),
        ("main_track_rc", ckpt_mt),
    ]

    for cond in conditions:
        cname = cond["name"]
        regime = cond["regime"]
        availability = float(cond.get("availability", 1.0))
        cond_out: Dict[str, Any] = {"by_seed": {}, "aggregated": {}, "wilson_ci": {}}

        seed_results: Dict[str, Dict[int, Dict]] = {
            "rule_based": {},
            "belief_heuristic": {},
            "model_a": {},
            "rc_safe_ppo": {},
            "main_track_rc": {},
        }

        for seed in seeds:
            base_cfg = ELIXIRConfig(**config.to_dict())
            base_cfg.seed = int(seed)
            base_cfg.resource_regime = regime
            base_cfg.observation_constraints = {
                "enabled": availability < 1.0,
                "availability": availability,
                "mask_mode": "derived",
                "mask_fill": "unknown",
            }

            bl = run_benchmark_for_config(
                base_cfg, policies=policies_baseline, include_trained=False,
            )
            for p in policies_baseline:
                if p in bl:
                    seed_results[p][int(seed)] = bl[p].metrics
                    seed_results[p][int(seed)]["deaths"] = sum(
                        1 for e in bl[p].raw_episodes if e.get("died")
                    )

            for model_key, ckpt in model_keys:
                if not Path(ckpt).exists():
                    continue
                cfg_m = ELIXIRConfig(**base_cfg.to_dict())
                cfg_m.checkpoint_path = ckpt
                cfg_m.logging = dict(cfg_m.logging)
                cfg_m.logging["benchmark_checkpoint"] = ckpt
                ra = run_benchmark_for_config(cfg_m, policies=["adaptive_safe_ppo"])
                if "adaptive_safe_ppo" in ra:
                    seed_results[model_key][int(seed)] = ra["adaptive_safe_ppo"].metrics
                    seed_results[model_key][int(seed)]["deaths"] = sum(
                        1 for e in ra["adaptive_safe_ppo"].raw_episodes if e.get("died")
                    )

            cond_out["by_seed"][str(seed)] = {
                p: seed_results[p].get(int(seed), {}) for p in seed_results
            }

        for model, by_seed in seed_results.items():
            if not by_seed:
                continue
            morts = [m["mortality_rate"] for m in by_seed.values()]
            deaths = sum(m.get("deaths", 0) for m in by_seed.values())
            total = config.benchmark_episodes * len(by_seed)
            lo, hi = wilson_ci(deaths, total)
            cond_out["aggregated"][model] = {
                "mortality_mean": float(sum(morts) / len(morts)),
                "mortality_std": float(np_std(morts)),
                "n_seeds": len(morts),
                "pooled_deaths": deaths,
                "pooled_episodes": total,
            }
            cond_out["wilson_ci"][model] = {"lo": lo, "hi": hi}

        for primary_key in ("main_track_rc", "rc_safe_ppo"):
            if seed_results[primary_key] and seed_results["rule_based"]:
                pk_deaths = sum(m.get("deaths", 0) for m in seed_results[primary_key].values())
                pk_total = config.benchmark_episodes * len(seed_results[primary_key])
                rb_deaths = sum(m.get("deaths", 0) for m in seed_results["rule_based"].values())
                rb_total = config.benchmark_episodes * len(seed_results["rule_based"])
                ft = fisher_test_with_direction(pk_deaths, pk_total, rb_deaths, rb_total)
                stats_summary[f"{cname}/{primary_key}"] = {
                    "vs_heuristic_p": ft["p_value"],
                    "vs_heuristic_p_fmt": ft["p_value_formatted"],
                    "significant_005": ft["significant_005"],
                    "model_better_than_heuristic": ft["a_better_than_b"],
                    "effect_pp": ft["effect_pp"],
                    "model_mortality_pooled": ft["a_mortality"],
                    "heuristic_mortality_pooled": ft["b_mortality"],
                }

        all_results[cname] = cond_out

    output_dir = experiment_output_dir(config, "neurips_main_track")
    save_study_artifacts(
        output_dir,
        config,
        {"summary": all_results, "statistics": stats_summary},
    )
    _write_main_track_summary_md(output_dir, all_results, stats_summary)
    return {"output_dir": str(output_dir), "results": all_results, "statistics": stats_summary}


def _write_main_track_summary_md(output_dir, results, stats) -> None:
    lines = [
        "# NeurIPS Main-Track Benchmark Summary",
        "",
        "> Coupled resource + partial observability protocol (multiseed, Wilson CIs).",
        "",
        "## Aggregated mortality (multiseed mean)",
        "",
        "| Condition | Heuristic | Model A | RC-Safe-PPO | RC-Safe-PPO++ |",
        "|:----------|----------:|--------:|------------:|--------------:|",
    ]
    for cname, data in results.items():
        agg = data.get("aggregated", {})
        h = agg.get("rule_based", {}).get("mortality_mean", float("nan"))
        a = agg.get("model_a", {}).get("mortality_mean", float("nan"))
        r = agg.get("rc_safe_ppo", {}).get("mortality_mean", float("nan"))
        m = agg.get("main_track_rc", {}).get("mortality_mean", float("nan"))
        lines.append(f"| {cname} | {h:.1%} | {a:.1%} | {r:.1%} | {m:.1%} |")

    lines.append("\n## Across-seed variability (mean ± SD)\n")
    for cname, data in results.items():
        agg = data.get("aggregated", {})
        for model in ("rule_based", "rc_safe_ppo", "main_track_rc"):
            if model in agg:
                m = agg[model]
                lines.append(
                    f"- **{cname}/{model}**: {m['mortality_mean']:.1%} ± {m['mortality_std']:.1%} "
                    f"(n={m['n_seeds']} seeds)"
                )

    lines.append("\n## Wilson 95% CI (pooled episodes)\n")
    for cname, data in results.items():
        ci = data.get("wilson_ci", {})
        for model, bounds in ci.items():
            if model == "main_track_rc" or model == "rc_safe_ppo":
                lines.append(
                    f"- **{cname}/{model}**: [{bounds['lo']:.1%}, {bounds['hi']:.1%}]"
                )

    lines.append("\n## Significance vs heuristic (directional)\n")
    lines.append("> Δ = heuristic − model (pp); positive Δ = model better.\n")
    for key, st in stats.items():
        better = "better" if st.get("model_better_than_heuristic") else "worse"
        sig = "yes" if st.get("significant_005") else "no"
        p_fmt = st.get("vs_heuristic_p_fmt") or st.get("rc_safe_ppo_vs_heuristic_p_fmt")
        if not p_fmt:
            p_raw = st.get("vs_heuristic_p") or st.get("rc_safe_ppo_vs_heuristic_p")
            from experiments.analysis.stats import format_p_value
            p_fmt = format_p_value(float(p_raw)) if p_raw is not None else "p=N/A"
        lines.append(
            f"- **{key}**: {p_fmt}, significant={sig}, "
            f"model {better}, Δ={st.get('effect_pp', 0):+.1f}pp"
        )
    (output_dir / "NEURIPS_MAIN_TRACK.md").write_text("\n".join(lines), encoding="utf-8")


def run_safety_stress_test(config: ELIXIRConfig) -> Dict[str, Any]:
    """Safety controller under coupled resource + partial-observation stress."""
    default_conditions = [
        {"name": "R0_full", "resource_regime": "R0", "observation_availability": 1.0},
        {"name": "R0_partial_25", "resource_regime": "R0", "observation_availability": 0.25},
        {"name": "R1_partial_50", "resource_regime": "R1", "observation_availability": 0.5},
        {"name": "R1_severe_25", "resource_regime": "R1", "observation_availability": 0.25},
    ]
    conditions = config.logging.get("stress_conditions") or default_conditions
    checkpoint = (
        config.checkpoint_path
        or config.logging.get("benchmark_checkpoint")
        or "models/resource_aware_mixed/adaptive_safe_ppo.zip"
    )
    all_results: Dict[str, Any] = {}

    for cond in conditions:
        name = cond["name"]
        stress_cfg = ELIXIRConfig(**config.to_dict())
        avail = float(cond.get("observation_availability", 1.0))
        stress_cfg.resource_regime = cond.get("resource_regime", "R0")
        stress_cfg.observation_availability = avail
        stress_cfg.observation_constraints = {
            "enabled": avail < 1.0,
            "availability": avail,
            "mask_mode": cond.get("mask_mode", "derived"),
            "mask_fill": "unknown",
        }
        stress_cfg.checkpoint_path = checkpoint
        stress_cfg.logging = dict(stress_cfg.logging)
        stress_cfg.logging["benchmark_checkpoint"] = checkpoint
        stress_cfg = _apply_checkpoint_to_config(stress_cfg, checkpoint)

        with_safety = run_benchmark_for_config(
            stress_cfg,
            policies=["adaptive_safe_ppo"],
            use_safety=True,
            include_trained=True,
        )
        without_safety = run_benchmark_for_config(
            stress_cfg,
            policies=["adaptive_safe_ppo"],
            use_safety=False,
            include_trained=True,
        )
        safe_m = _results_to_summary(with_safety).get("adaptive_safe_ppo", {})
        unsafe_m = _results_to_summary(without_safety).get("adaptive_safe_ppo", {})
        delta_pp = (unsafe_m.get("mortality_rate", 0) - safe_m.get("mortality_rate", 0)) * 100

        all_results[name] = {
            "condition": cond,
            "with_safety": safe_m,
            "without_safety": unsafe_m,
            "safety_mortality_delta_pp": delta_pp,
            "safety_reduces_mortality": delta_pp > 0,
        }

    output_dir = experiment_output_dir(config, "safety_stress_test")
    save_study_artifacts(output_dir, config, {"summary": all_results})
    lines = [
        "# Safety Stress Test — Coupled Constraints",
        "",
        f"> Checkpoint: `{checkpoint}` | Episodes: {config.benchmark_episodes}",
        "",
        "| Condition | With safety | Without safety | Δ (unsafe − safe) pp |",
        "|:----------|------------:|---------------:|---------------------:|",
    ]
    for name, block in all_results.items():
        ws = block["with_safety"].get("mortality_rate", 0)
        wos = block["without_safety"].get("mortality_rate", 0)
        lines.append(
            f"| {name} | {ws:.1%} | {wos:.1%} | {block['safety_mortality_delta_pp']:+.1f} |"
        )
    (output_dir / "SAFETY_STRESS_TEST.md").write_text("\n".join(lines), encoding="utf-8")
    return {"output_dir": str(output_dir), "results": all_results}


STUDY_DISPATCH = {
    "resource": run_resource_study,
    "resource_aware_eval": run_resource_aware_eval,
    "reward_ablation": run_reward_ablation,
    "neurips_primary": run_neurips_primary_benchmark,
    "neurips_main_track": run_neurips_main_track_benchmark,
    "observation": run_observation_study,
    "observation_delay": run_observation_delay_study,
    "observation_mask_validation": run_observation_mask_validation,
    "safety_ablation": run_safety_ablation,
    "component_ablation": run_component_ablation,
    "distribution_shift": run_distribution_shift,
    "cross_scenario": run_cross_scenario_study,
    "multiseed": run_multiseed_study,
    "failure_analysis": run_failure_analysis,
    "pareto_analysis": run_pareto_analysis,
    "counterfactual": run_counterfactual_study,
    "safety_stress_test": run_safety_stress_test,
}

try:
    from experiments.hardening import HARDENING_DISPATCH
    STUDY_DISPATCH.update(HARDENING_DISPATCH)
except ImportError:
    pass

try:
    from experiments.pinn.studies import PINN_DISPATCH
    STUDY_DISPATCH.update(PINN_DISPATCH)
except ImportError:
    pass
