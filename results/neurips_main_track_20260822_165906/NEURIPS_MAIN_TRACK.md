# NeurIPS Main-Track Benchmark Summary

> Coupled resource + partial observability protocol (multiseed, Wilson CIs).

## Aggregated mortality (multiseed mean)

| Condition | Heuristic | Model A | RC-Safe-PPO | RC-Safe-PPO++ |
|:----------|----------:|--------:|------------:|--------------:|
| R0_full | 58.0% | 65.6% | 41.6% | 82.8% |
| R1_full | 100.0% | 100.0% | 100.0% | 100.0% |
| R0_partial | 77.6% | 78.0% | 84.8% | 88.8% |
| R1_partial | 100.0% | 100.0% | 100.0% | 100.0% |
| R0_severe_partial | 80.0% | 81.2% | 86.0% | 84.8% |

## Across-seed variability (mean ± SD)

- **R0_full/rule_based**: 58.0% ± 12.5% (n=5 seeds)
- **R0_full/rc_safe_ppo**: 41.6% ± 7.7% (n=5 seeds)
- **R0_full/main_track_rc**: 82.8% ± 19.2% (n=5 seeds)
- **R1_full/rule_based**: 100.0% ± 0.0% (n=5 seeds)
- **R1_full/rc_safe_ppo**: 100.0% ± 0.0% (n=5 seeds)
- **R1_full/main_track_rc**: 100.0% ± 0.0% (n=5 seeds)
- **R0_partial/rule_based**: 77.6% ± 14.0% (n=5 seeds)
- **R0_partial/rc_safe_ppo**: 84.8% ± 20.6% (n=5 seeds)
- **R0_partial/main_track_rc**: 88.8% ± 15.8% (n=5 seeds)
- **R1_partial/rule_based**: 100.0% ± 0.0% (n=5 seeds)
- **R1_partial/rc_safe_ppo**: 100.0% ± 0.0% (n=5 seeds)
- **R1_partial/main_track_rc**: 100.0% ± 0.0% (n=5 seeds)
- **R0_severe_partial/rule_based**: 80.0% ± 23.4% (n=5 seeds)
- **R0_severe_partial/rc_safe_ppo**: 86.0% ± 20.1% (n=5 seeds)
- **R0_severe_partial/main_track_rc**: 84.8% ± 20.6% (n=5 seeds)

## Wilson 95% CI (pooled episodes)

- **R0_full/rc_safe_ppo**: [35.7%, 47.8%]
- **R0_full/main_track_rc**: [77.6%, 87.0%]
- **R1_full/rc_safe_ppo**: [98.5%, 100.0%]
- **R1_full/main_track_rc**: [98.5%, 100.0%]
- **R0_partial/rc_safe_ppo**: [79.8%, 88.7%]
- **R0_partial/main_track_rc**: [84.3%, 92.1%]
- **R1_partial/rc_safe_ppo**: [98.5%, 100.0%]
- **R1_partial/main_track_rc**: [98.5%, 100.0%]
- **R0_severe_partial/rc_safe_ppo**: [81.2%, 89.8%]
- **R0_severe_partial/main_track_rc**: [79.8%, 88.7%]

## Significance vs heuristic (directional)

> Δ = heuristic − model (pp); positive Δ = model better.

- **R0_full/rc_safe_ppo**: p < 0.001, significant=yes, model better, Δ=+16.4pp
- **R0_full/main_track_rc**: p < 0.001, significant=yes, model worse, Δ=-24.8pp
- **R1_full/rc_safe_ppo**: p = 1.0000, significant=no, model worse, Δ=+0.0pp
- **R1_full/main_track_rc**: p = 1.0000, significant=no, model worse, Δ=+0.0pp
- **R0_partial/rc_safe_ppo**: p = 0.0513, significant=no, model worse, Δ=-7.2pp
- **R0_partial/main_track_rc**: p = 0.001, significant=yes, model worse, Δ=-11.2pp
- **R1_partial/rc_safe_ppo**: p = 1.0000, significant=no, model worse, Δ=+0.0pp
- **R1_partial/main_track_rc**: p = 1.0000, significant=no, model worse, Δ=+0.0pp
- **R0_severe_partial/rc_safe_ppo**: p = 0.0952, significant=no, model worse, Δ=-6.0pp
- **R0_severe_partial/main_track_rc**: p = 0.1962, significant=no, model worse, Δ=-4.8pp