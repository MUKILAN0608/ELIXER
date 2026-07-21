# ELIXIR Publication Benchmark Report

**Generated:** 2026-07-18T17:36:20.458299  
**Episodes per policy:** 100  
**Checkpoint:** `models\mortality_focus\checkpoints\adaptive_safe_ppo_250000_steps.zip`

## Summary
Adaptive Safe PPO: 19.0% mortality, 116.2 mean survival steps, 6.8 constraint violations (100 episodes). Mortality significantly lower than random (p=1.10e-15). Survival time significantly higher than random (p=4.67e-17).

## Primary Results

| Policy | Mortality | Survival Time | Constraint Violations | Organ Damage |
|--------|-----------|---------------|----------------------|--------------|
| Random | 75.0% [65.7, 82.5] | 71.5 [63.4, 80.2] | 33.9 | 0.362 |
| Heuristic | 71.0% [61.5, 79.0] | 81.9 [75.5, 88.2] | 25.5 | 0.340 |
| Expert | 67.0% [57.3, 75.4] | 81.0 [74.5, 87.9] | 24.6 | 0.352 |
| **Adaptive Safe PPO (Ours)** | 19.0% [12.5, 27.8] | 116.2 [114.6, 117.8] | 6.8 | 0.160 |

## Statistical Significance vs Random

| Metric | Random | Ours | p-value | Significant |
|--------|--------|------|---------|-------------|
| mortality_rate | 0.750 | 0.190 | 1.10e-15 | **Yes** |
| survival_time | 71.510 | 116.250 | 4.67e-17 | **Yes** |
| constraint_violations | 33.930 | 6.810 | 7.24e-23 | **Yes** |
| organ_damage | 0.362 | 0.160 | 6.49e-11 | **Yes** |

## Methods
Evaluation on coupled digital-twin trauma simulator with hierarchical 5-level safety controller. Adaptive Safe PPO trained for 200k timesteps with Belief Transformer encoding. Baselines: random, heuristic, and rule-based expert clinician policy. Mortality CI: Wilson score interval; continuous metrics: bootstrap 95% CI (2000 resamples). Mortality significance: Fisher exact test; continuous metrics: Welch t-test.

## Limitations
- Simulator-based evaluation only; not validated on real clinical data.
- Expert and heuristic baselines are rule-based, not human clinicians.
- Results specific to seed and scenario distribution used during training.