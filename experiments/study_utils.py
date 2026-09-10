"""Shared utilities for research experiment execution and artifact export."""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from config.experiment import ELIXIRConfig
from experiments.benchmark import BenchmarkResult, BenchmarkSuite, create_baseline_policies
from experiments.env_factory import make_env_factory
from publication.reporter import PublicationReporter
from reproducibility.seed import set_global_seed


def git_commit_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def collect_metadata(config: ELIXIRConfig, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    meta = {
        "timestamp": datetime.now().isoformat(),
        "git_commit": git_commit_hash(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "seed": config.seed,
        "config": config.to_dict(),
    }
    try:
        import torch
        meta["pytorch_version"] = torch.__version__
    except ImportError:
        meta["pytorch_version"] = None
    if extra:
        meta.update(extra)
    return meta


def experiment_output_dir(config: ELIXIRConfig, name: Optional[str] = None) -> Path:
    base = Path(config.logging.get("results_dir", "results"))
    exp_name = name or config.experiment_type or "experiment"
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = base / f"{exp_name}_{ts}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    (out / "tables").mkdir(exist_ok=True)
    return out


def save_study_artifacts(
    output_dir: Path,
    config: ELIXIRConfig,
    results: Dict[str, Any],
    *,
    metadata_extra: Optional[Dict[str, Any]] = None,
) -> str:
    config.save(str(output_dir / "config.json"))
    metadata = collect_metadata(config, metadata_extra)
    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)

    summary = results.get("summary", results)
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    if "confidence_intervals" in results:
        with open(output_dir / "confidence_intervals.json", "w", encoding="utf-8") as f:
            json.dump(results["confidence_intervals"], f, indent=2, default=str)

    if "comparison" in results:
        with open(output_dir / "comparison.json", "w", encoding="utf-8") as f:
            json.dump(results["comparison"], f, indent=2, default=str)

    _write_metrics_csv(output_dir / "metrics.csv", summary)
    return str(output_dir)


def _write_metrics_csv(path: Path, summary: Dict[str, Any]) -> None:
    if not summary:
        return
    if not all(
        isinstance(v, dict) and "mortality_rate" in v
        for v in summary.values()
    ):
        return
    policies = list(summary.keys())
    metrics = sorted(first.keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["policy"] + metrics)
        for policy in policies:
            row = [policy]
            for metric in metrics:
                val = summary[policy].get(metric, "")
                row.append(val)
            writer.writerow(row)


def _infer_architecture_from_checkpoint(checkpoint: str) -> dict:
    """Detect model architecture flags from SB3 checkpoint."""
    flags = {
        "use_transformer": False,
        "use_quantum": False,
        "use_neuro_symbolic": False,
        "transformer_seq_len": 8,
    }
    try:
        from stable_baselines3.common.save_util import load_from_zip_file
        data, _, _ = load_from_zip_file(str(checkpoint), print_system_info=False)
        obs_dim = int(data["observation_space"].shape[0])
        if obs_dim > 12 and obs_dim % 12 == 0:
            flags["use_transformer"] = True
            flags["transformer_seq_len"] = obs_dim // 12
        policy_kwargs = data.get("policy_kwargs") or {}
        fe_class = policy_kwargs.get("features_extractor_class")
        if fe_class is not None:
            name = getattr(fe_class, "__name__", str(fe_class))
            if "Quantum" in name or "quantum" in name.lower():
                flags["use_quantum"] = True
                flags["use_transformer"] = True
            if "NeuroSymbolic" in name or "neuro" in name.lower():
                flags["use_neuro_symbolic"] = True
                flags["use_transformer"] = True
            if "Transformer" in name and not flags["use_quantum"]:
                flags["use_transformer"] = True
        fe_kwargs = policy_kwargs.get("features_extractor_kwargs") or {}
        if "seq_len" in fe_kwargs:
            flags["transformer_seq_len"] = int(fe_kwargs["seq_len"])
    except Exception:
        pass
    return flags


def _apply_checkpoint_to_config(config: ELIXIRConfig, checkpoint: str) -> ELIXIRConfig:
    flags = _infer_architecture_from_checkpoint(checkpoint)
    if flags["use_transformer"]:
        config.use_transformer = True
    if flags["use_quantum"]:
        config.use_quantum = True
    if flags["use_neuro_symbolic"]:
        config.use_neuro_symbolic = True
    config.hyperparameters = dict(config.hyperparameters)
    config.hyperparameters["transformer_seq_len"] = flags["transformer_seq_len"]
    return config


def load_trained_policy(config: ELIXIRConfig):
    checkpoint = (
        config.checkpoint_path
        or config.logging.get("benchmark_checkpoint")
    )
    if not checkpoint or not Path(checkpoint).exists():
        return None

    config = _apply_checkpoint_to_config(config, str(checkpoint))

    from rl.algorithms.adaptive_safe_ppo import AdaptiveSafePPO

    hp = config.hyperparameters
    agent = AdaptiveSafePPO(
        use_transformer=config.use_transformer,
        use_quantum=config.use_quantum,
        use_neuro_symbolic=config.use_neuro_symbolic,
        learning_rate=hp.get("learning_rate", 3e-4),
        gamma=hp.get("gamma", 0.99),
        n_steps=hp.get("n_steps", 2048),
        batch_size=hp.get("batch_size", 64),
        risk_penalty_weight=hp.get("risk_penalty_weight", 1.0),
        death_penalty=hp.get("death_penalty", -100.0),
        survival_bonus=hp.get("survival_bonus", 50.0),
        transformer_seq_len=hp.get("transformer_seq_len", 8),
        transformer_features_dim=hp.get("transformer_features_dim", 128),
        transformer_layers=hp.get("transformer_layers", 2),
        transformer_nhead=hp.get("transformer_nhead", 4),
        quantum_n_qubits=hp.get("quantum_n_qubits", 4),
        quantum_layers=hp.get("quantum_layers", 3),
        symbolic_dim=hp.get("symbolic_dim", 32),
    ).build()
    try:
        agent.load(str(checkpoint))
    except Exception as exc:
        print(f"[ELIXIR] Warning: failed to load checkpoint {checkpoint}: {exc}")
        return None
    return agent


def run_benchmark_for_config(
    config: ELIXIRConfig,
    *,
    policies: Optional[List[str]] = None,
    phenotype_preset: Optional[str] = None,
    scenario: Optional[str] = None,
    use_safety: Optional[bool] = None,
    include_trained: bool = True,
) -> Dict[str, BenchmarkResult]:
    set_global_seed(config.seed)
    trained = load_trained_policy(config) if include_trained else None
    all_policies = create_baseline_policies(model=None, include_untrained_rl=True)

    if policies:
        all_policies = {k: v for k, v in all_policies.items() if k in policies}

    if trained is not None and (not policies or "adaptive_safe_ppo" in policies):
        all_policies["adaptive_safe_ppo"] = trained

    # Separate transformer policy from baselines (different observation space)
    transformer_policy = all_policies.pop("adaptive_safe_ppo", None)

    bench_safety = config.safety_enabled if use_safety is None else use_safety
    results: Dict[str, BenchmarkResult] = {}

    if all_policies:
        suite = BenchmarkSuite(
            env_factory=make_env_factory(
                config,
                phenotype_preset=phenotype_preset,
                scenario=scenario,
                use_safety=False,
                stack_transformer_history=False,
            ),
            n_episodes=config.benchmark_episodes,
            max_steps=config.max_steps,
            use_safety=bench_safety,
            seed=config.seed,
        )
        results.update(suite.run(all_policies))

    if transformer_policy is not None:
        trained_suite = BenchmarkSuite(
            env_factory=make_env_factory(
                config,
                phenotype_preset=phenotype_preset,
                scenario=scenario,
                use_safety=False,
                stack_transformer_history=True,
            ),
            n_episodes=config.benchmark_episodes,
            max_steps=config.max_steps,
            use_safety=bench_safety,
            seed=config.seed,
        )
        results["adaptive_safe_ppo"] = trained_suite._evaluate_policy(
            transformer_policy, "adaptive_safe_ppo"
        )

    return results


def aggregate_multiseed(results_by_seed: Dict[int, Dict[str, BenchmarkResult]]) -> Dict[str, Any]:
    policies = next(iter(results_by_seed.values())).keys()
    metrics = next(iter(next(iter(results_by_seed.values())).values())).metrics.keys()
    summary: Dict[str, Dict[str, Dict[str, float]]] = {}

    for policy in policies:
        summary[policy] = {}
        for metric in metrics:
            values = [
                results_by_seed[s][policy].metrics[metric]
                for s in results_by_seed
                if policy in results_by_seed[s]
            ]
            arr = np.asarray(values, dtype=float)
            mean = float(np.mean(arr)) if len(arr) else 0.0
            std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            ci_half = 1.96 * std / np.sqrt(len(arr)) if len(arr) > 1 else 0.0
            summary[policy][metric] = {
                "mean": mean,
                "std": std,
                "ci_low": mean - ci_half,
                "ci_high": mean + ci_half,
                "n_seeds": len(arr),
            }
    return summary


def export_publication_copy(output_dir: Path, study_name: str, summary: Dict[str, Any]) -> None:
    if not summary:
        return
    # Flatten nested summaries (e.g. component_ablation variants, distribution_shift phenotypes)
    flat: Dict[str, Dict[str, float]] = {}
    for key, val in summary.items():
        if isinstance(val, dict) and val and isinstance(next(iter(val.values())), dict):
            if "mortality_rate" in val or "summary" in val:
                inner = val.get("summary", val)
                if isinstance(inner, dict) and inner:
                    sample = next(iter(inner.values()))
                    if isinstance(sample, dict) and "mortality_rate" in sample:
                        for policy, metrics in inner.items():
                            flat[f"{key}/{policy}"] = metrics
                        continue
            for sub_key, sub_val in val.items():
                if isinstance(sub_val, dict) and "mortality_rate" in sub_val:
                    flat[f"{key}/{sub_key}"] = sub_val
        elif isinstance(val, dict) and "mortality_rate" in val:
            flat[key] = val
    if not flat:
        flat = summary
    pub_dir = Path("publication")
    pub_dir.mkdir(parents=True, exist_ok=True)
    csv_path = pub_dir / f"{study_name}.csv"
    _write_metrics_csv(csv_path, summary)
    reporter = PublicationReporter(output_dir=str(output_dir / "tables"))
    reporter.save_benchmark_table(flat)
    reporter.save_latex_table(flat, label=f"tab:{study_name}")
