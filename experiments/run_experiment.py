"""Unified experiment runner for ELIXIR research platform."""

from __future__ import annotations

import argparse
from pathlib import Path

from config.experiment import ELIXIRConfig
from experiments.ablation import AblationStudy
from experiments.benchmark import BenchmarkSuite, create_baseline_policies
from publication.reporter import PublicationReporter
from reproducibility.seed import set_global_seed


def run_experiment(config_path: str = "config/default_experiment.yaml") -> None:
    path = Path(config_path)
    if path.suffix == ".yaml":
        config = ELIXIRConfig.from_yaml(str(path))
    else:
        config = ELIXIRConfig.from_json(str(path))

    set_global_seed(config.seed)
    reporter = PublicationReporter(output_dir="publications")

    print(f"[ELIXIR] Running experiment: {config.algorithm}")
    print(f"[ELIXIR] Seed: {config.seed}, Mode: {config.learning_mode}")

    # Train
    if config.algorithm == "adaptive_safe_ppo":
        from rl.algorithms.adaptive_safe_ppo import AdaptiveSafePPO
        agent = AdaptiveSafePPO().build()
        agent.learn(total_timesteps=config.total_timesteps)
        agent.save(f"{config.logging['model_dir']}/adaptive_safe_ppo")
        trained = agent
    else:
        from rl.agent import create_agent
        trained, env = create_agent()
        trained.learn(total_timesteps=config.total_timesteps)
        trained.save(f"{config.logging['model_dir']}/elixir_model")

    # Benchmark
    policies = create_baseline_policies(model=trained)
    suite = BenchmarkSuite(n_episodes=config.benchmark_episodes, seed=config.seed)
    results = suite.run(policies)
    bench_dict = {name: r.metrics for name, r in results.items()}

    reporter.save_benchmark_table(bench_dict)
    reporter.save_latex_table(bench_dict)
    reporter.plot_benchmark_comparison(bench_dict)

    # Ablation
    ablation_output = None
    if any(config.ablation.values()):
        study = AblationStudy(base_config=config, n_episodes=config.eval_episodes)
        ablation_output = study.run()
        study.save(ablation_output)

    reporter.generate_report(bench_dict, ablation_output, config.to_dict())
    print("[ELIXIR] Experiment complete. Results saved to publications/")


def main():
    parser = argparse.ArgumentParser(description="ELIXIR Experiment Runner")
    parser.add_argument("--config", default="config/default_experiment.yaml")
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--ablation-only", action="store_true")
    args = parser.parse_args()

    if args.benchmark_only:
        suite = BenchmarkSuite()
        results = suite.run(create_baseline_policies())
        reporter = PublicationReporter()
        reporter.save_benchmark_table({n: r.metrics for n, r in results.items()})
        return

    if args.ablation_only:
        study = AblationStudy()
        output = study.run()
        study.save(output)
        print(f"Ablation saved: {output}")
        return

    run_experiment(args.config)


if __name__ == "__main__":
    main()
