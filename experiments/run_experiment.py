"""Unified experiment runner for ELIXIR research platform."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.experiment import ELIXIRConfig
from experiments.benchmark import BenchmarkSuite, create_baseline_policies
from experiments.env_factory import make_env_factory
from experiments.studies import STUDY_DISPATCH
from experiments.study_utils import (
    experiment_output_dir,
    export_publication_copy,
    run_benchmark_for_config,
    save_study_artifacts,
)
from publication.reporter import PublicationReporter
from reproducibility.seed import set_global_seed


def run_experiment(config_path: str, *, train: bool = True) -> dict:
    path = Path(config_path)
    config = ELIXIRConfig.from_yaml(str(path)) if path.suffix == ".yaml" else ELIXIRConfig.from_json(str(path))
    set_global_seed(config.seed)

    exp_type = config.experiment_type or "benchmark"
    print(f"[ELIXIR] Experiment type: {exp_type}")
    print(f"[ELIXIR] Seed: {config.seed}")

    if exp_type in STUDY_DISPATCH:
        return STUDY_DISPATCH[exp_type](config)

    # Default: train (optional) + benchmark
    trained = None
    if train and config.total_timesteps > 0:
        from scripts.train_and_benchmark import train_and_benchmark
        return train_and_benchmark(str(path), benchmark_only=False)

    results = run_benchmark_for_config(config)
    summary = {name: r.metrics for name, r in results.items()}
    comparison = BenchmarkSuite(
        env_factory=make_env_factory(config),
        n_episodes=config.benchmark_episodes,
        seed=config.seed,
    ).compare(results, baseline="random")

    output_dir = experiment_output_dir(config, "benchmark")
    save_study_artifacts(
        output_dir,
        config,
        {"summary": summary, "comparison": comparison},
    )
    export_publication_copy(output_dir, "main_benchmark", summary)
    reporter = PublicationReporter(output_dir=str(output_dir / "tables"))
    reporter.generate_report(summary, config=config.to_dict())
    print(f"[ELIXIR] Benchmark complete: {output_dir}")
    return {"output_dir": str(output_dir), "summary": summary, "comparison": comparison}


def main():
    parser = argparse.ArgumentParser(description="ELIXIR unified research experiment runner")
    parser.add_argument("--config", default="config/experiments/baseline.yaml")
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--no-train", action="store_true")
    args = parser.parse_args()

    if args.benchmark_only:
        config = ELIXIRConfig.from_yaml(args.config)
        config.experiment_type = config.experiment_type or "benchmark"
        if config.experiment_type in STUDY_DISPATCH:
            out = STUDY_DISPATCH[config.experiment_type](config)
        else:
            out = run_experiment(args.config, train=False)
        print(f"[ELIXIR] Done: {out.get('output_dir', 'complete')}")
        return

    out = run_experiment(args.config, train=not args.no_train)
    print(f"[ELIXIR] Done: {out.get('output_dir', out.get('report', 'complete'))}")


if __name__ == "__main__":
    main()
