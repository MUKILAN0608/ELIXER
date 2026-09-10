# ELIXIR Experiment Guide

## Quick Start

```bash
# Default PPO training
python main.py

# Adaptive Safe PPO (original contribution)
python main.py --algorithm adaptive_safe_ppo --timesteps 50000

# Expert demo
python main.py --mode demo

# Full experiment pipeline (train + benchmark + ablation + publication)
python -m experiments.run_experiment --config config/default_experiment.yaml

# Benchmark only
python -m experiments.run_experiment --benchmark-only

# Ablation only
python -m experiments.run_experiment --ablation-only
```

## Research Experiments

Reproducible studies for NeurIPS-grade evaluation:

```bash
# Resource constraints (R0 / R1 / R2)
python experiments/run_experiment.py --config config/experiments/resource_full.yaml --benchmark-only

# Partial observability (100% / 75% / 50% / 25%)
python experiments/run_experiment.py --config config/experiments/observation_100.yaml --benchmark-only

# Safety controller ablation (modes A–D)
python experiments/run_experiment.py --config config/experiments/safety_ablation.yaml --benchmark-only

# Safety stress test (coupled resource + partial obs)
python experiments/run_experiment.py --config config/experiments/safety_stress_test.yaml --benchmark-only

# Distribution shift across patient phenotypes
python experiments/run_experiment.py --config config/experiments/distribution_shift.yaml --benchmark-only

# Multi-seed evaluation (42, 123, 2026, 3407, 7777)
python experiments/run_experiment.py --config config/experiments/multiseed.yaml --benchmark-only

# Component ablation (classical vs quantum vs full hybrid)
python -m experiments.run_experiment --config config/experiments/component_ablation.yaml --benchmark-only

# Observation delay (0/1/2/4/8 steps)
python -m experiments.run_experiment --config config/experiments/observation_delay.yaml --benchmark-only

# Mask-mode validation (random vs physiological vs derived)
python -m experiments.run_experiment --config config/experiments/observation_mask_validation.yaml --benchmark-only

# Cross-scenario generalization
python -m experiments.run_experiment --config config/experiments/cross_scenario.yaml --benchmark-only

# Resource Pareto analysis (extended regimes)
python -m experiments.run_experiment --config config/experiments/pareto_analysis.yaml --benchmark-only

# Failure analysis + counterfactual regret
python -m experiments.run_experiment --config config/experiments/failure_analysis.yaml --benchmark-only
python -m experiments.run_experiment --config config/experiments/counterfactual.yaml --benchmark-only

# Reward ablation study
python -m experiments.run_experiment --config config/experiments/reward_ablation.yaml --benchmark-only

# Resource-aware Model A/B/C comparison (after training)
python -m experiments.run_experiment --config config/experiments/resource_aware_eval.yaml --benchmark-only

# Resource-aware training (Phase E)
python scripts/train_resource_aware.py --curriculum mixed --timesteps 100000
```

Results → `results/<experiment>_<timestamp>/` (config, metrics CSV, JSON, figures).

See [`docs/RESOURCE_CONSTRAINTS.md`](docs/RESOURCE_CONSTRAINTS.md) · [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)

## Configuration

Edit `config/default_experiment.yaml` or create a custom JSON config:

```yaml
seed: 42
algorithm: adaptive_safe_ppo
learning_mode: hybrid  # pure_rl | offline_rl | hybrid | expert_guided
total_timesteps: 200000
benchmark_episodes: 50

ablation:
  safety_controller: true
  risk_reward: true
  transformer: true
```

Load programmatically:

```python
from config.experiment import ELIXIRConfig
cfg = ELIXIRConfig.from_yaml("config/default_experiment.yaml")
```

## Reproducibility

```python
from reproducibility.seed import set_global_seed
set_global_seed(42)

from reproducibility.tracker import ExperimentTracker, ExperimentConfig
tracker = ExperimentTracker(ExperimentConfig(name="my_run"))
tracker.log_scalar("reward", 10.5)
```

## Benchmarking

```python
from experiments.benchmark import BenchmarkSuite, create_baseline_policies

suite = BenchmarkSuite(n_episodes=50, seed=42)
results = suite.run(create_baseline_policies(model=trained_agent))
comparison = suite.compare(results, baseline="random")
suite.save_results(results, "logs/benchmarks")
```

## Ablation Studies

```python
from experiments.ablation import AblationStudy
from config.experiment import ELIXIRConfig

study = AblationStudy(base_config=ELIXIRConfig(), n_episodes=30)
output = study.run()
latex = study.to_latex_table(output["results"])
study.save(output)
```

## Publication Outputs

Results are saved to `publications/`:
- CSV benchmark tables
- LaTeX tables
- PDF figures (learning curves, comparisons)
- JSON/Markdown experiment reports

## Running Tests

```bash
pytest tests/ -v
```
