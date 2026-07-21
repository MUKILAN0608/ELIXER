# ELIXIR Publication Benchmark Report

**Generated:** 2026-07-18T19:14:53.749463  
**Episodes per policy:** 100  
**Checkpoint:** `C:\ELIXER\ELIXER\models\mortality_focus\checkpoints\adaptive_safe_ppo_250000_steps.zip`

## Summary
Adaptive Safe PPO: 1.0% mortality, 118.8 mean survival steps, 1.9 constraint violations (100 episodes). Mortality significantly lower than random (p=7.07e-33). Survival time significantly higher than random (p=1.64e-16).

## Primary Results

| Policy | Mortality | Survival Time | Constraint Violations | Organ Damage |
|--------|-----------|---------------|----------------------|--------------|
| Random | 77.0% [67.8, 84.2] | 78.5 [70.3, 85.8] | 36.9 | 0.309 |
| Heuristic | 61.0% [51.2, 70.0] | 85.4 [78.1, 92.4] | 25.9 | 0.359 |
| Expert | 73.0% [63.6, 80.7] | 75.5 [69.0, 82.4] | 23.3 | 0.366 |
| **Adaptive Safe PPO (Ours)** | 1.0% [0.2, 5.4] | 118.8 [116.4, 120.0] | 1.9 | 0.212 |

## Statistical Significance vs Random

| Metric | Random | Ours | p-value | Significant |
|--------|--------|------|---------|-------------|
| mortality_rate | 0.770 | 0.010 | 7.07e-33 | **Yes** |
| survival_time | 78.550 | 118.810 | 1.64e-16 | **Yes** |
| constraint_violations | 36.890 | 1.920 | 1.44e-33 | **Yes** |
| organ_damage | 0.309 | 0.212 | 7.28e-04 | **Yes** |

## Methods
Evaluation on coupled digital-twin trauma simulator with hierarchical 5-level safety controller. Adaptive Safe PPO trained for 200k timesteps with Belief Transformer encoding. Baselines: random, heuristic, and rule-based expert clinician policy. Mortality CI: Wilson score interval; continuous metrics: bootstrap 95% CI (2000 resamples). Mortality significance: Fisher exact test; continuous metrics: Welch t-test.

## Limitations
- Simulator-based evaluation only; not validated on real clinical data.
- Expert and heuristic baselines are rule-based, not human clinicians.
- Results specific to seed and scenario distribution used during training.