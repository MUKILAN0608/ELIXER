# ELIXIR Publication Benchmark Report

**Generated:** 2026-07-18T15:53:54.690327  
**Episodes per policy:** 100  
**Checkpoint:** `C:\ELIXER\ELIXER\models\checkpoints\adaptive_safe_ppo_200000_steps.zip`

## Summary
Adaptive Safe PPO: 0.0% mortality, 120.0 mean survival steps, 0.0 constraint violations (100 episodes). Mortality significantly lower than random (p=9.42e-47). Survival time significantly higher than random (p=1.07e-20).

## Primary Results

| Policy | Mortality | Survival Time | Constraint Violations | Organ Damage |
|--------|-----------|---------------|----------------------|--------------|
| Random | 91.0% [83.8, 95.2] | 76.9 [69.7, 84.2] | 38.3 | 0.301 |
| Heuristic | 69.0% [59.4, 77.2] | 79.9 [73.1, 86.8] | 24.5 | 0.362 |
| Expert | 66.0% [56.3, 74.5] | 79.2 [72.6, 85.9] | 24.2 | 0.352 |
| **Adaptive Safe PPO (Ours)** | 0.0% [0.0, 3.7] | 120.0 [120.0, 120.0] | 0.0 | 0.076 |

## Statistical Significance vs Random

| Metric | Random | Ours | p-value | Significant |
|--------|--------|------|---------|-------------|
| mortality_rate | 0.910 | 0.000 | 9.42e-47 | **Yes** |
| survival_time | 76.930 | 120.000 | 1.07e-20 | **Yes** |
| constraint_violations | 38.320 | 0.000 | 5.04e-36 | **Yes** |
| organ_damage | 0.301 | 0.076 | 1.26e-20 | **Yes** |

## Methods
Evaluation on coupled digital-twin trauma simulator with hierarchical 5-level safety controller. Adaptive Safe PPO trained for 200k timesteps with Belief Transformer encoding. Baselines: random, heuristic, and rule-based expert clinician policy. Mortality CI: Wilson score interval; continuous metrics: bootstrap 95% CI (2000 resamples). Mortality significance: Fisher exact test; continuous metrics: Welch t-test.

## Limitations
- Simulator-based evaluation only; not validated on real clinical data.
- Expert and heuristic baselines are rule-based, not human clinicians.
- Results specific to seed and scenario distribution used during training.