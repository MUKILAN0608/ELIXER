# ELIXIR Publication Benchmark Report

**Generated:** 2026-07-18T17:05:46.516506  
**Episodes per policy:** 100  
**Checkpoint:** `models\mortality_focus\checkpoints\adaptive_safe_ppo_75000_steps.zip`

## Summary
Adaptive Safe PPO: 86.0% mortality, 78.2 mean survival steps, 0.0 constraint violations (100 episodes).

## Primary Results

| Policy | Mortality | Survival Time | Constraint Violations | Organ Damage |
|--------|-----------|---------------|----------------------|--------------|
| Random | 82.0% [73.3, 88.3] | 75.8 [68.2, 83.4] | 36.9 | 0.298 |
| Heuristic | 71.0% [61.5, 79.0] | 79.3 [72.7, 86.3] | 24.2 | 0.372 |
| Expert | 71.0% [61.5, 79.0] | 81.0 [74.4, 87.7] | 25.0 | 0.360 |
| **Adaptive Safe PPO (Ours)** | 86.0% [77.9, 91.5] | 78.2 [71.9, 84.6] | 0.0 | 0.234 |

## Statistical Significance vs Random

| Metric | Random | Ours | p-value | Significant |
|--------|--------|------|---------|-------------|
| mortality_rate | 0.820 | 0.860 | 5.63e-01 | No |
| survival_time | 75.830 | 78.180 | 6.34e-01 | No |
| constraint_violations | 36.880 | 0.000 | 4.09e-37 | **Yes** |
| organ_damage | 0.298 | 0.234 | 1.19e-02 | **Yes** |

## Methods
Evaluation on coupled digital-twin trauma simulator with hierarchical 5-level safety controller. Adaptive Safe PPO trained for 200k timesteps with Belief Transformer encoding. Baselines: random, heuristic, and rule-based expert clinician policy. Mortality CI: Wilson score interval; continuous metrics: bootstrap 95% CI (2000 resamples). Mortality significance: Fisher exact test; continuous metrics: Welch t-test.

## Limitations
- Simulator-based evaluation only; not validated on real clinical data.
- Expert and heuristic baselines are rule-based, not human clinicians.
- Results specific to seed and scenario distribution used during training.