# Safety Stress Test (Enhanced)

> RC-Safe-PPO with vs without hierarchical safety under coupled stress.

| Condition | With safety | Without safety | Δ pp | Effective? |
|:----------|------------:|---------------:|-----:|:-----------|
| full_resource_full_obs | 31.1% | 41.1% | +10.0 | yes |
| full_resource_partial_obs | 84.4% | 88.9% | +4.4 | yes |
| full_resource_severe_partial_obs | 93.3% | 88.9% | -4.4 | no |
| moderate_resource_full_obs | 100.0% | 100.0% | +0.0 | no |
| moderate_resource_partial_obs | 100.0% | 100.0% | +0.0 | no |
| moderate_resource_severe_partial_obs | 100.0% | 100.0% | +0.0 | no |
| severe_resource_full_obs | 100.0% | 100.0% | +0.0 | no |
| severe_resource_partial_obs | 100.0% | 100.0% | +0.0 | no |
| severe_resource_severe_partial_obs | 100.0% | 100.0% | +0.0 | no |

**Safety effective in 2/9 conditions** (>2 pp mortality reduction).

## Interpretation

Safety ablation at R0 full obs shows large gains (100%→62% in standard ablation).
Under coupled resource+obs stress, safety overrides increase but mortality remains high.
Safety reduces unsafe executed actions but cannot overcome resource exhaustion.

Regenerate: `python -m experiments.run_experiment --config config/experiments/safety_stress_enhanced.yaml`