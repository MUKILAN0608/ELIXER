# ELIXIR Research Report

**Generated:** 2026-08-22 17:27:02

> Auto-generated from `results/` artifacts. Simulation research only — not clinical evidence.

## Executive summary

ELIXIR evaluates **safe reinforcement learning** for trauma resuscitation under **resource scarcity**
and **partial observability**. Under rigorous multiseed benchmarking, RC-Safe-PPO beats
heuristics at R0 full observation (41.6% vs 58.0%) but **not under partial obs or R1**.
Hybrid quantum components do not improve outcomes. Safety controllers contribute measurably.

> Canonical numbers: run `python publication/generate_results.py`

**Claim summary:** 5 supported · 0 partially supported · 4 not supported

## Completed studies

| Study | Latest run |
|:------|:-----------|
| benchmark | `results\benchmark_20260822_115251` |
| multiseed | `results\multiseed_20260822_120721` |
| resource_constraints | `results\resource_constraints_20260822_115353` |
| observation_constraints | `results\observation_constraints_20260822_115514` |
| safety_ablation | `results\safety_ablation_20260822_115807` |
| component_ablation | `results\component_ablation_20260822_120403` |
| distribution_shift | `results\distribution_shift_20260822_120525` |
| cross_scenario | `results\cross_scenario_20260822_120629` |
| observation_delay | `results\observation_delay_20260822_115609` |
| observation_mask_validation | `results\observation_mask_validation_20260822_115703` |
| pareto_analysis | `results\pareto_analysis_20260822_120801` |
| failure_analysis | `results\failure_analysis_20260822_120819` |
| resource_aware_eval | `results\resource_aware_eval_20260822_143556` |
| reward_ablation | `results\reward_ablation_20260822_124357` |
| neurips_main_track | `results\neurips_main_track_20260822_165906` |
| neurips_primary | `results\neurips_primary_20260822_144908` |

## Claim classification

| Claim | Status | Evidence |
|:------|:-------|:---------|
| Adaptive Safe PPO reduces mortality vs rule-based heuristic (multiseed, unconstrained) | **NOT SUPPORTED** | ASP=56.8%, heuristic=54.4% (5 seeds, 50 eps/seed) |
| Adaptive Safe PPO outperforms random policy (multiseed) | **SUPPORTED** | ASP=56.8%, random=69.2% |
| Policy achieves near-zero mortality under standard benchmark | **NOT SUPPORTED** | Single-seed benchmark mortality=67.0% (seed 42, 100 eps) |
| Resource scarcity degrades policy performance | **SUPPORTED** | R0=84.0%, R2=100.0% mortality (Adaptive Safe PPO) |
| Safety controller reduces mortality | **SUPPORTED** | PPO no safety (A)=100.0%, ASP + safety (D)=62.0% |
| Quantum/hybrid components improve performance | **NOT SUPPORTED** | Classical=64.0%, full hybrid=74.0% |
| RC-Safe-PPO beats heuristic under R0 primary protocol (multiseed) | **SUPPORTED** | RC=41.6%, heuristic=58.0% (canonical main_track) |
| Mixed resource curriculum training improves R0 performance | **SUPPORTED** | Model A=82.0%, RC-Safe-PPO (Model B)=52.0% |
| Clinical deployment readiness | **NOT SUPPORTED** | Simulation-only; no real-patient validation |

## Limitations

- Simulation-only digital twin; no external clinical validation
- Policies trained under full resources; poor generalization at R1/R2
- Observation masking artifacts possible under random masking (use derived mode)
- Single checkpoint (250k steps); no hyperparameter sweep

## Recommended next steps

1. External validation (second domain or clinical dataset)
2. Trained fair RL baselines (PPO/DQN/SAC with matched budget)
3. Partial-observability architecture fix (RC-Safe-PPO++ regressed)
4. Safety stress test under coupled constraints
