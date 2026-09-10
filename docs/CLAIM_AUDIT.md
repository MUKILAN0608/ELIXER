# Claim Audit (Auto-generated from Canonical Results)

> Git commit: `0b6604e721f10b8a6775efd8a3add7036dad5461` | Protocol: `config/protocols/main_track.yaml`

| Claim | Status | Evidence |
|:------|:-------|:---------|
| RC-Safe-PPO improves simulated mortality vs heuristic at R0 full obs | **SUPPORTED** | RC=41.6%, heuristic=58.0% (canonical main_track) |
| RC-Safe-PPO consistently outperforms heuristic across all conditions | **NOT SUPPORTED** | R0_partial RC=84.8% vs heuristic=77.6% |
| Coupled curriculum (RC-Safe-PPO++) improves over resource-only training | **NOT SUPPORTED** | R0_full: RC=41.6% vs RC++=82.8% (negative ablation) |
| RC-Safe-PPO maintains advantage under resource scarcity (R1) | **NOT SUPPORTED** | All models 100% mortality at R1 |
| RC-Safe-PPO robust under partial observability | **NOT SUPPORTED** | R0_partial RC=84.8% worse than heuristic |
| Safety controller reduces mortality | **SUPPORTED** | Safety ablation: PPO no safety 100% vs ASP+safety 62% |
| Quantum/hybrid beats classical | **NOT SUPPORTED** | Component ablation: classical 64.0% vs full hybrid 74.0% |
| Clinical deployment readiness | **NOT SUPPORTED** | Simulation-only platform |

## Correct primary claim (paper-ready)

> RC-Safe-PPO significantly improves simulated mortality under the full-resource,
> full-observation condition, but this advantage is not preserved under resource
> scarcity or partial observability.

Regenerate: `python publication/generate_results.py`