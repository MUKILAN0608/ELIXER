# ELIXIR-PINN Claim Audit

Every claim vs measured evidence. Status: **SUPPORTED** | **PARTIALLY SUPPORTED** | **NOT SUPPORTED** | **PENDING**

## Canonical ELIXER claims (preserved — not PINN-specific)

| Claim | Status | Evidence |
|:------|:-------|:---------|
| RC-Safe-PPO beats heuristic @ R0 full (41.6% vs 58.0%) | SUPPORTED | `results/neurips_main_track_20260822_165906` |
| RC-Safe-PPO worse @ R0 partial vs heuristic | SUPPORTED | Main track tables |
| RC-Safe-PPO++ negative ablation @ R0 full | SUPPORTED | Main track ablation |
| Simulation-only; no clinical validation | SUPPORTED | All docs |

## PINN-specific claims

| Claim | Status | Evidence required |
|:------|:-------|:------------------|
| PINN residual reduces transition RMSE vs pure neural | **SUPPORTED** | PINN RMSE 3.92 vs pure 67.26 (`physics_validation.json`); ablation 4.15 vs 8.88 |
| Physics violation rate < 0.5 on holdout | **SUPPORTED** | PVR = 0.0 on 1228 holdout transitions |
| PINN improves mortality @ R0 full (H1) | **PENDING** | Requires RC-Safe-PPO checkpoint + `main_benchmark.json` |
| PINN helps partial observability (H2/H6) | **PENDING** | Requires benchmark @ obs=0.5 |
| Physics shield reduces violations without catastrophic policy override (H5) | **PENDING** | Requires shield metrics from benchmark |
| PINN justifies compute cost (H10) | **PARTIALLY SUPPORTED** | Training ~30s for 40 epochs / 1769 transitions (`train_metadata.json`) |

## Forbidden claims (never without external validation)

- Clinical efficacy or deployment readiness
- Real patient outcome improvement
- Superiority to human clinicians

## Auto-update

Run after experiments:

```powershell
python publication/generate_pinn_results.py
```

Updates hypothesis classifications in `docs/ELIXIR_PINN_HYPOTHESES.md`.

## README / paper guardrails

Do not add PINN mortality numbers to README until `main_benchmark.json` exists with ≥5 seeds.
