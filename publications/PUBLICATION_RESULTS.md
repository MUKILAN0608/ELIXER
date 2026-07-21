# ELIXIR Publication Benchmark Report

**Generated:** 2026-07-20T22:28:01.088160  
**Episodes per policy:** 100  
**Checkpoint:** `C:\ELIXER\ELIXER\models\full_hybrid\checkpoints\adaptive_safe_ppo_20000_steps.zip`

## Summary
Adaptive Safe PPO: 12.0% mortality, 116.8 mean survival steps, 3.5 constraint violations (100 episodes). Mortality significantly lower than random (p=3.76e-26). Survival time significantly higher than random (p=3.08e-17).

## Primary Results

| Policy | Mortality | Survival Time | Constraint Violations | Organ Damage |
|--------|-----------|---------------|----------------------|--------------|
| Random | 84.0% [75.6, 89.9] | 79.1 [71.9, 86.0] | 38.0 | 0.293 |
| Heuristic | 64.0% [54.2, 72.7] | 84.3 [77.4, 90.8] | 25.7 | 0.355 |
| Expert | 66.0% [56.3, 74.5] | 84.6 [78.0, 91.4] | 26.2 | 0.335 |
| **Adaptive Safe PPO (Ours)** | 12.0% [7.0, 19.8] | 116.8 [114.7, 118.5] | 3.5 | 0.129 |

## Statistical Significance vs Random

| Metric | Random | Ours | p-value | Significant |
|--------|--------|------|---------|-------------|
| mortality_rate | 0.840 | 0.120 | 3.76e-26 | **Yes** |
| survival_time | 79.120 | 116.750 | 3.08e-17 | **Yes** |
| constraint_violations | 38.020 | 3.470 | 3.94e-37 | **Yes** |
| organ_damage | 0.293 | 0.129 | 1.70e-13 | **Yes** |

## Methods
Evaluation on coupled digital-twin trauma simulator with hierarchical 5-level safety controller. Adaptive Safe PPO trained for 200k timesteps with Belief Transformer encoding. Baselines: random, heuristic, and rule-based expert clinician policy. Mortality CI: Wilson score interval; continuous metrics: bootstrap 95% CI (2000 resamples). Mortality significance: Fisher exact test; continuous metrics: Welch t-test.

## Limitations
- Simulator-based evaluation only; not validated on real clinical data.
- Expert and heuristic baselines are rule-based, not human clinicians.
- Results specific to seed and scenario distribution used during training.