# ELIXIR-P2B-CDE Claim Audit (final)

> Simulation-only. Labels: SUPPORTED / PARTIALLY SUPPORTED / NOT SUPPORTED / INSUFFICIENT EVIDENCE.

_Generated 2026-08-26T11:51:21.302369_

| Claim | Status | Evidence |
|:--|:--|:--|
| Neural CDE substantially improves long-horizon physiological prediction | **SUPPORTED** | 5-seed h20: ODE 31.4 -> CDE 6.5 (79% reduction); leakage-audited (docs/CDE_LEAKAGE_AUDIT.md) |
| PhINN reduces physiological consistency error | **SUPPORTED** | E PhCE 0.003 vs C 0.020 |
| BINN reduces biological consistency error | **SUPPORTED** | F BCE 0.003 vs C 0.019 |
| PINN improves physical consistency | **SUPPORTED** | D PCE 0.092 vs C 0.137 |
| GNN improves one-step predictive accuracy | **NOT SUPPORTED** | C RMSE 3.315 vs B 3.211 |
| P2B improves Safe RL under partial observation | **PARTIALLY SUPPORTED** | obs0.75 G-A=-0.053; obs0.5 G-A=+0.013; obs0.25 G-A=+0.040 (n.s.); trained RC-Safe-PPO base (validated) |
| P2B improves resource robustness | **NOT SUPPORTED** | P2B wins 0/1 R1 cells (n.s.) |
| SCD is a useful reliability indicator | **NOT SUPPORTED** | SCD~error pearson -0.42 (negative, definitional artifact); total-consistency~error positive but weak — see docs/SCD_AUDIT.md |
| P2B generalizes better under distribution shift | **PARTIALLY SUPPORTED** | G degradation +0.264 vs B +0.310 (single seed) |

## Forbidden claims (NEVER made)
- P2B is clinically validated — **NEVER**
- P2B is clinically deployable — **NEVER**
- P2B improves patient outcomes — **NEVER**

The system is simulation-only (TraumaDigitalTwin).