# ELIXIR-P2B-CDE Hypotheses (final)

> Auto-classified from `results/p2b/*.json` + audits. H9 reflects the SCD audit override.

_Generated 2026-08-26T11:51:21.301776_

| ID | Hypothesis | Status | Evidence |
|:--|:--|:--|:--|
| H1 | GNN improves predictive performance (one-step RMSE) | **NOT SUPPORTED** | C RMSE 3.315 vs B 3.211 |
| H2 | Neural CDE improves long-horizon prediction | **SUPPORTED** | 5-seed h20: ODE 31.4 -> CDE 6.5 (79% reduction) |
| H3 | PINN improves physical consistency | **SUPPORTED** | D PCE 0.092 vs C 0.137 |
| H4 | PhINN improves physiological consistency | **SUPPORTED** | E PhCE 0.003 vs C 0.020 |
| H5 | BINN improves biological consistency | **SUPPORTED** | F BCE 0.003 vs C 0.019 |
| H6 | P2B improves partial-observation Safe RL | **PARTIALLY SUPPORTED** | obs0.75 G-A=-0.053; obs0.5 G-A=+0.013; obs0.25 G-A=+0.040 (n.s.) |
| H7 | P2B becomes more useful as observations decrease | **PARTIALLY SUPPORTED** | trend not monotone as obs decreases; obs0.75 G-A=-0.053; obs0.5 G-A=+0.013; obs0.25 G-A=+0.040 (n.s.) |
| H8 | P2B improves resource robustness | **NOT SUPPORTED** | P2B wins 0/1 R1 cells (n.s.) |
| H9 | Scientific Constraint Disagreement is a useful reliability indicator | **NOT SUPPORTED** | SCD~error pearson -0.42 (negative, definitional artifact); total-consistency~error positive but weak — see docs/SCD_AUDIT.md |
| H10 | P2B generalizes better under distribution shift | **PARTIALLY SUPPORTED** | G degradation +0.264 vs B +0.310 (single seed) |