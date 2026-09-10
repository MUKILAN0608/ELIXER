# ELIXIR-PINN Hypotheses

Each hypothesis is classified after experiments run via `publication/generate_pinn_results.py`.

| ID | Hypothesis | Primary metric |
|:---|:-----------|:---------------|
| H1 | ELIXIR-PINN improves simulated mortality over RC-Safe-PPO under full-resource/full-observation | Mortality @ R0 full |
| H2 | ELIXIR-PINN improves robustness under partial observability | Δ mortality @ 50% obs |
| H3 | ELIXIR-PINN reduces physics-inconsistency violations | PVR on holdout transitions |
| H4 | ELIXIR-PINN reduces unsafe actions | SVR / constraint violations |
| H5 | ELIXIR-PINN improves robustness under resource scarcity | Mortality @ R1 vs R0 |
| H6 | Physics-informed state reconstruction helps under incomplete obs | C vs A @ partial obs |
| H7 | Uncertainty-aware shielding reduces catastrophic failures under shift | Mortality @ distribution shift |
| H8 | Physics-informed residual generalizes to unseen phenotypes | Cross-phenotype RMSE |
| H9 | Better safety/resource/performance trade-off than ordinary Safe PPO | Pareto vs Model A |
| H10 | Computational cost justified by robustness/safety gains | Runtime vs H2/H4 effect sizes |

## Classification labels

- **SUPPORTED** — pre-registered direction confirmed with meaningful effect
- **PARTIALLY SUPPORTED** — direction correct but small or seed-sensitive
- **NOT SUPPORTED** — no measurable benefit under evaluated conditions
- **INSUFFICIENT DATA** — experiment not yet run

## Canonical baseline (unchanged)

RC-Safe-PPO @ R0 full: **41.6%** mortality (canonical run `neurips_main_track_20260822_165906`). PINN experiments do not overwrite this result.

## Honest outcome cases (Phase 40)

- **Case A:** PINN improves mortality → report magnitude + uncertainty
- **Case B:** No mortality gain but better physics/safety → report PVR/SIR
- **Case C:** PINN helps only under partial observation → primary contribution
- **Case D:** PINN does not help → conclude no downstream benefit under evaluated conditions

All outcomes are acceptable.

## Measured classifications (auto-generated)

- **H1:** NOT SUPPORTED
- **H2:** SUPPORTED
- **H3:** SUPPORTED
- **H4:** NOT SUPPORTED
- **H5:** NOT SUPPORTED
- **H6:** SUPPORTED
- **H7:** INSUFFICIENT DATA
- **H8:** INSUFFICIENT DATA
- **H9:** INSUFFICIENT DATA
- **H10:** INSUFFICIENT DATA

_Generated 2026-08-23T19:32:30.407616_
