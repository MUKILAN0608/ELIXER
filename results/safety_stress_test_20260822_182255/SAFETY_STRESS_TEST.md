# Safety Stress Test — Coupled Constraints

> Checkpoint: `models/resource_aware_mixed/adaptive_safe_ppo.zip` | Episodes: 40

| Condition | With safety | Without safety | Δ (unsafe − safe) pp |
|:----------|------------:|---------------:|---------------------:|
| R0_full | 45.0% | 42.5% | -2.5 |
| R0_partial_25 | 100.0% | 100.0% | +0.0 |
| R1_partial_50 | 100.0% | 100.0% | +0.0 |
| R1_severe_25 | 100.0% | 100.0% | +0.0 |