# ELIXIR Publication Benchmark Report

**Generated:** 2026-07-19T09:46:27.846303  
**Episodes per policy:** 100  
**Checkpoint:** `C:\ELIXER\ELIXER\models\mortality_focus\checkpoints\adaptive_safe_ppo_250000_steps.zip`

## Summary
Adaptive Safe PPO: 30.0% mortality, 109.8 mean survival steps, 6.4 constraint violations (100 episodes). Mortality significantly lower than random (p=3.33e-12). Survival time significantly higher than random (p=5.67e-12).

## Primary Results

| Policy | Mortality | Survival Time | Constraint Violations | Organ Damage |
|--------|-----------|---------------|----------------------|--------------|
| Random | 79.0% [70.0, 85.8] | 77.2 [70.0, 84.6] | 37.0 | 0.299 |
| Heuristic | 71.0% [61.5, 79.0] | 82.4 [75.6, 89.0] | 25.3 | 0.352 |
| Expert | 69.0% [59.4, 77.2] | 83.2 [76.7, 89.5] | 26.1 | 0.334 |
| **Adaptive Safe PPO (Ours)** | 30.0% [21.9, 39.6] | 109.8 [105.2, 113.6] | 6.4 | 0.300 |

## Statistical Significance vs Random

| Metric | Random | Ours | p-value | Significant |
|--------|--------|------|---------|-------------|
| mortality_rate | 0.790 | 0.300 | 3.33e-12 | **Yes** |
| survival_time | 77.210 | 109.770 | 5.67e-12 | **Yes** |
| constraint_violations | 36.990 | 6.380 | 5.87e-30 | **Yes** |
| organ_damage | 0.299 | 0.300 | 9.76e-01 | No |

## Methods
Evaluation on coupled digital-twin trauma simulator with hierarchical 5-level safety controller. Adaptive Safe PPO trained for 200k timesteps with Belief Transformer encoding. Baselines: random, heuristic, and rule-based expert clinician policy. Mortality CI: Wilson score interval; continuous metrics: bootstrap 95% CI (2000 resamples). Mortality significance: Fisher exact test; continuous metrics: Welch t-test.

## Limitations
- Simulator-based evaluation only; not validated on real clinical data.
- Expert and heuristic baselines are rule-based, not human clinicians.
- Results specific to seed and scenario distribution used during training.