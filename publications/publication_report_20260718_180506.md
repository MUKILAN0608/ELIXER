# ELIXIR Publication Benchmark Report

**Generated:** 2026-07-18T18:05:07.548038  
**Episodes per policy:** 100  
**Checkpoint:** `C:\ELIXER\ELIXER\models\mortality_focus\checkpoints\adaptive_safe_ppo_250000_steps.zip`

## Summary
Adaptive Safe PPO: 16.0% mortality, 116.7 mean survival steps, 5.3 constraint violations (100 episodes). Mortality significantly lower than random (p=4.15e-23). Survival time significantly higher than random (p=2.60e-21).

## Primary Results

| Policy | Mortality | Survival Time | Constraint Violations | Organ Damage |
|--------|-----------|---------------|----------------------|--------------|
| Random | 84.0% [75.6, 89.9] | 70.5 [63.0, 77.8] | 34.6 | 0.316 |
| Heuristic | 58.0% [48.2, 67.2] | 87.5 [80.5, 93.7] | 26.8 | 0.336 |
| Expert | 64.0% [54.2, 72.7] | 84.8 [78.0, 91.8] | 26.1 | 0.346 |
| **Adaptive Safe PPO (Ours)** | 16.0% [10.1, 24.4] | 116.7 [114.7, 118.4] | 5.3 | 0.220 |

## Statistical Significance vs Random

| Metric | Random | Ours | p-value | Significant |
|--------|--------|------|---------|-------------|
| mortality_rate | 0.840 | 0.160 | 4.15e-23 | **Yes** |
| survival_time | 70.530 | 116.730 | 2.60e-21 | **Yes** |
| constraint_violations | 34.570 | 5.340 | 1.14e-28 | **Yes** |
| organ_damage | 0.316 | 0.220 | 4.33e-04 | **Yes** |

## Methods
Evaluation on coupled digital-twin trauma simulator with hierarchical 5-level safety controller. Adaptive Safe PPO trained for 200k timesteps with Belief Transformer encoding. Baselines: random, heuristic, and rule-based expert clinician policy. Mortality CI: Wilson score interval; continuous metrics: bootstrap 95% CI (2000 resamples). Mortality significance: Fisher exact test; continuous metrics: Welch t-test.

## Limitations
- Simulator-based evaluation only; not validated on real clinical data.
- Expert and heuristic baselines are rule-based, not human clinicians.
- Results specific to seed and scenario distribution used during training.