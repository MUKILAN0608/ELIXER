"""Publication-grade benchmark on the 200k Adaptive Safe PPO checkpoint."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.experiment import ELIXIRConfig
from experiments.benchmark import BenchmarkSuite, create_baseline_policies
from publication.reporter import PublicationReporter
from reproducibility.seed import set_global_seed
from scripts.train_and_benchmark import (
    _apply_checkpoint_obs_config,
    _build_agent,
    _find_latest_checkpoint,
)


def _resolve_checkpoint(config: ELIXIRConfig, checkpoint_dir: Path, save_path: Path) -> str:
    explicit = config.logging.get("benchmark_checkpoint")
    if explicit:
        path = Path(explicit)
        if path.exists():
            return str(path.resolve())
        print(
            f"[ELIXIR] Configured checkpoint not found ({explicit}); "
            "falling back to latest available checkpoint."
        )

    target = checkpoint_dir / f"adaptive_safe_ppo_{config.total_timesteps}_steps.zip"
    if target.exists():
        return str(target)

    latest = _find_latest_checkpoint(checkpoint_dir)
    if latest:
        return latest

    fallback = save_path.with_suffix(".zip")
    if fallback.exists():
        return str(fallback)

    raise FileNotFoundError(
        "No trained model found. Expected "
        f"{target} or set logging.benchmark_checkpoint in config."
    )


def run_publication_benchmark(config_path: str = "config/publication_benchmark.yaml") -> dict:
    path = Path(config_path)
    config = ELIXIRConfig.from_yaml(str(path))

    model_dir = Path(config.logging.get("model_dir", "models/"))
    checkpoint_dir = Path(config.logging.get("checkpoint_dir", model_dir / "checkpoints"))
    save_path = model_dir / "adaptive_safe_ppo"

    set_global_seed(config.seed)

    load_path = _resolve_checkpoint(config, checkpoint_dir, save_path)
    print(f"[ELIXIR] Publication benchmark — loading checkpoint: {load_path}")
    print(f"[ELIXIR] Episodes per policy: {config.benchmark_episodes}")

    config = _apply_checkpoint_obs_config(config, load_path)
    agent = _build_agent(config)
    agent.load(load_path)

    # Pin canonical model to the evaluated checkpoint
    canonical = save_path.with_suffix(".zip")
    shutil.copy(load_path, canonical)
    live_dir = model_dir / "live_checkpoints"
    live_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(load_path, live_dir / "model_latest.zip")

    # Also sync to global dashboard paths
    global_live = Path("models/live_checkpoints")
    global_live.mkdir(parents=True, exist_ok=True)
    shutil.copy(load_path, global_live / "model_latest.zip")
    shutil.copy(load_path, Path("models/adaptive_safe_ppo.zip"))

    from env.trauma_env import TraumaEnv

    baseline_policies = create_baseline_policies(include_untrained_rl=False)
    suite = BenchmarkSuite(
        env_factory=lambda: TraumaEnv(seed=config.seed),
        n_episodes=config.benchmark_episodes,
        seed=config.seed,
    )

    print("[ELIXIR] Evaluating baselines...")
    results = suite.run(baseline_policies)

    def trained_env_factory():
        if hasattr(agent, "env") and agent.env is not None:
            return agent.env
        return TraumaEnv(seed=config.seed)

    trained_suite = BenchmarkSuite(
        env_factory=trained_env_factory,
        n_episodes=config.benchmark_episodes,
        seed=config.seed,
    )
    print("[ELIXIR] Evaluating Adaptive Safe PPO...")
    results["adaptive_safe_ppo"] = trained_suite._evaluate_policy(
        agent, "adaptive_safe_ppo"
    )

    comparison = suite.compare(results, baseline="random")

    reporter = PublicationReporter(output_dir="publications")
    table_path = reporter.save_publication_table(results)
    sig_path = reporter.save_significance_table(comparison)
    latex_path = reporter.save_publication_latex(results)
    figure_path = reporter.plot_publication_figure(results)
    report_path = reporter.generate_publication_report(
        results,
        comparison,
        config=config.to_dict(),
        checkpoint=load_path,
    )

    bench_dict = {name: r.metrics for name, r in results.items()}
    ci_dict = {name: r.confidence_intervals for name, r in results.items()}

    output = {
        "benchmark": bench_dict,
        "confidence_intervals": ci_dict,
        "comparison": comparison,
        "report": report_path,
        "table": table_path,
        "significance_table": sig_path,
        "latex": latex_path,
        "figure": figure_path,
        "checkpoint": load_path,
        "n_episodes": config.benchmark_episodes,
    }

    out_path = Path("logs/publication_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"[ELIXIR] Publication table: {table_path}")
    print(f"[ELIXIR] Significance table: {sig_path}")
    print(f"[ELIXIR] LaTeX table: {latex_path}")
    print(f"[ELIXIR] Figure: {figure_path}")
    print(f"[ELIXIR] Report: {report_path}")
    print(f"[ELIXIR] Canonical summary: publications/PUBLICATION_RESULTS.md")
    return output


def main():
    parser = argparse.ArgumentParser(description="Run publication-grade ELIXIR benchmark")
    parser.add_argument(
        "--config",
        default="config/publication_benchmark.yaml",
        help="Publication benchmark config",
    )
    args = parser.parse_args()
    run_publication_benchmark(args.config)


if __name__ == "__main__":
    main()
