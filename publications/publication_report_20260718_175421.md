# ELIXIR Publication Benchmark Report

**Generated:** 2026-07-18T17:54:22.399606  
**Episodes per policy:** 100  
**Checkpoint:** `C:\ELIXER\ELIXER\models\mortality_focus\checkpoints\adaptive_safe_ppo_300000_steps.zip`

## Summary
Adaptive Safe PPO: 59.0% mortality, 85.4 mean survival steps, 12.5 constraint violations (100 episodes). Mortality significantly lower than random (p=4.85e-06). Survival time significantly higher than random (p=2.13e-04).

## Primary Results

| Policy | Mortality | Survival Time | Constraint Violations | Organ Damage |
|--------|-----------|---------------|----------------------|--------------|
| Random | 88.0% [80.2, 93.0] | 65.2 [57.8, 73.4] | 31.4 | 0.339 |
| Heuristic | 76.0% [66.8, 83.3] | 78.8 [72.1, 85.5] | 24.3 | 0.363 |
| Expert | 69.0% [59.4, 77.2] | 81.5 [75.1, 87.9] | 25.4 | 0.352 |
| **Adaptive Safe PPO (Ours)** | 59.0% [49.2, 68.1] | 85.4 [78.4, 92.9] | 12.5 | 0.231 |

## Statistical Significance vs Random

| Metric | Random | Ours | p-value | Significant |
|--------|--------|------|---------|-------------|
| mortality_rate | 0.880 | 0.590 | 4.85e-06 | **Yes** |
| survival_time | 65.150 | 85.370 | 2.13e-04 | **Yes** |
| constraint_violations | 31.390 | 12.510 | 5.18e-15 | **Yes** |
| organ_damage | 0.339 | 0.231 | 3.37e-04 | **Yes** |

## Methods
Evaluation on coupled digital-twin trauma simulator with hierarchical 5-level safety controller. Adaptive Safe PPO trained for 200k timesteps with Belief Transformer encoding. Baselines: random, heuristic, and rule-based expert clinician policy. Mortality CI: Wilson score interval; continuous metrics: bootstrap 95% CI (2000 resamples). Mortality significance: Fisher exact test; continuous metrics: Welch t-test.

## Limitations
- Simulator-based evaluation only; not validated on real clinical data.
- Expert and heuristic baselines are rule-based, not human clinicians.
- Results specific to seed and scenario distribution used during training.