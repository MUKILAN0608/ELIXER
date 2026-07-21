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
