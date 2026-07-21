# ELIXIR Publication Benchmark Report

**Generated:** 2026-07-18T15:55:35.059033  
**Episodes per policy:** 100  
**Checkpoint:** `C:\ELIXER\ELIXER\models\checkpoints\adaptive_safe_ppo_200000_steps.zip`

## Summary
Adaptive Safe PPO: 52.0% mortality, 97.7 mean survival steps, 0.0 constraint violations (100 episodes). Mortality significantly lower than random (p=7.26e-07). Survival time significantly higher than random (p=1.18e-08).

## Primary Results

| Policy | Mortality | Survival Time | Constraint Violations | Organ Damage |
|--------|-----------|---------------|----------------------|--------------|
| Random | 85.0% [76.7, 90.7] | 69.1 [61.4, 77.1] | 33.2 | 0.348 |
| Heuristic | 67.0% [57.3, 75.4] | 86.1 [79.3, 92.5] | 27.0 | 0.320 |
| Expert | 71.0% [61.5, 79.0] | 80.8 [74.4, 87.0] | 25.4 | 0.333 |
| **Adaptive Safe PPO (Ours)** | 52.0% [42.3, 61.5] | 97.7 [92.7, 102.5] | 0.0 | 0.070 |

## Statistical Significance vs Random

| Metric | Random | Ours | p-value | Significant |
|--------|--------|------|---------|-------------|
| mortality_rate | 0.850 | 0.520 | 7.26e-07 | **Yes** |
| survival_time | 69.080 | 97.700 | 1.18e-08 | **Yes** |
| constraint_violations | 33.180 | 0.000 | 1.02e-31 | **Yes** |
| organ_damage | 0.348 | 0.070 | 7.20e-20 | **Yes** |

## Methods
Evaluation on coupled digital-twin trauma simulator with hierarchical 5-level safety controller. Adaptive Safe PPO trained for 200k timesteps with Belief Transformer encoding. Baselines: random, heuristic, and rule-based expert clinician policy. Mortality CI: Wilson score interval; continuous metrics: bootstrap 95% CI (2000 resamples). Mortality significance: Fisher exact test; continuous metrics: Welch t-test.

## Limitations
- Simulator-based evaluation only; not validated on real clinical data.
- Expert and heuristic baselines are rule-based, not human clinicians.
- Results specific to seed and scenario distribution used during training.