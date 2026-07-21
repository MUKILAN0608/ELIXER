# ELIXIR Publication Benchmark Report

**Generated:** 2026-07-18T19:14:07.658292  
**Episodes per policy:** 100  
**Checkpoint:** `C:\ELIXER\ELIXER\models\mortality_focus\checkpoints\adaptive_safe_ppo_250000_steps.zip`

## Summary
Adaptive Safe PPO: 1.0% mortality, 120.0 mean survival steps, 6.2 constraint violations (100 episodes). Mortality significantly lower than random (p=4.40e-35). Survival time significantly higher than random (p=2.41e-19).

## Primary Results

| Policy | Mortality | Survival Time | Constraint Violations | Organ Damage |
|--------|-----------|---------------|----------------------|--------------|
| Random | 80.0% [71.1, 86.7] | 74.5 [66.6, 82.4] | 36.4 | 0.333 |
| Heuristic | 61.0% [51.2, 70.0] | 85.9 [78.9, 93.2] | 26.4 | 0.350 |
| Expert | 73.0% [63.6, 80.7] | 80.7 [73.4, 87.5] | 24.7 | 0.358 |
| **Adaptive Safe PPO (Ours)** | 1.0% [0.2, 5.4] | 120.0 [120.0, 120.0] | 6.2 | 0.127 |

## Statistical Significance vs Random

| Metric | Random | Ours | p-value | Significant |
|--------|--------|------|---------|-------------|
| mortality_rate | 0.800 | 0.010 | 4.40e-35 | **Yes** |
| survival_time | 74.470 | 120.000 | 2.41e-19 | **Yes** |
| constraint_violations | 36.350 | 6.150 | 1.24e-27 | **Yes** |
| organ_damage | 0.333 | 0.127 | 1.05e-13 | **Yes** |

## Methods
Evaluation on coupled digital-twin trauma simulator with hierarchical 5-level safety controller. Adaptive Safe PPO trained for 200k timesteps with Belief Transformer encoding. Baselines: random, heuristic, and rule-based expert clinician policy. Mortality CI: Wilson score interval; continuous metrics: bootstrap 95% CI (2000 resamples). Mortality significance: Fisher exact test; continuous metrics: Welch t-test.

## Limitations
- Simulator-based evaluation only; not validated on real clinical data.
- Expert and heuristic baselines are rule-based, not human clinicians.
- Results specific to seed and scenario distribution used during training.