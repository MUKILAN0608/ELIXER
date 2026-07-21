# ELIXIR Publication Benchmark Report

**Generated:** 2026-07-18T16:46:23.946647  
**Episodes per policy:** 100  
**Checkpoint:** `C:\ELIXER\ELIXER\models\checkpoints\adaptive_safe_ppo_200000_steps.zip`

## Summary
Adaptive Safe PPO: 22.0% mortality, 116.9 mean survival steps, 0.0 constraint violations (100 episodes). Mortality significantly lower than random (p=3.60e-16). Survival time significantly higher than random (p=2.22e-18).

## Primary Results

| Policy | Mortality | Survival Time | Constraint Violations | Organ Damage |
|--------|-----------|---------------|----------------------|--------------|
| Random | 79.0% [70.0, 85.8] | 71.5 [63.5, 79.5] | 33.9 | 0.357 |
| Heuristic | 57.0% [47.2, 66.3] | 89.3 [82.3, 96.2] | 27.4 | 0.320 |
| Expert | 69.0% [59.4, 77.2] | 80.4 [73.8, 87.0] | 24.6 | 0.350 |
| **Adaptive Safe PPO (Ours)** | 22.0% [15.0, 31.1] | 116.9 [115.6, 118.1] | 0.0 | 0.071 |

## Statistical Significance vs Random

| Metric | Random | Ours | p-value | Significant |
|--------|--------|------|---------|-------------|
| mortality_rate | 0.790 | 0.220 | 3.60e-16 | **Yes** |
| survival_time | 71.480 | 116.930 | 2.22e-18 | **Yes** |
| constraint_violations | 33.920 | 0.000 | 6.18e-31 | **Yes** |
| organ_damage | 0.357 | 0.071 | 1.40e-19 | **Yes** |

## Methods
Evaluation on coupled digital-twin trauma simulator with hierarchical 5-level safety controller. Adaptive Safe PPO trained for 200k timesteps with Belief Transformer encoding. Baselines: random, heuristic, and rule-based expert clinician policy. Mortality CI: Wilson score interval; continuous metrics: bootstrap 95% CI (2000 resamples). Mortality significance: Fisher exact test; continuous metrics: Welch t-test.

## Limitations
- Simulator-based evaluation only; not validated on real clinical data.
- Expert and heuristic baselines are rule-based, not human clinicians.
- Results specific to seed and scenario distribution used during training.