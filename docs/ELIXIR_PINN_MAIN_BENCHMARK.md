# ELIXIR-PINN Main Benchmark

> Compared against canonical RC-Safe-PPO baseline (41.6% @ R0 full). Simulation-only.

**Condition:** R0_obs1.0

| Variant | Mean mortality | ± SD |
|:--------|---------------:|-----:|
| A: RC-Safe-PPO | 36.8% | 14.6% |
| B: + learned dynamics | 49.2% | 12.0% |
| C: + PINN reconstruction | 42.8% | 16.8% |
| D: + uncertainty | 59.6% | 10.9% |
| E: + shield | 56.0% | 3.7% |

Regenerate: `python -m experiments.run_experiment --config config/elixir_pinn/pinn_full.yaml`