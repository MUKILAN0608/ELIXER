# ELIXIR-PINN Failure Analysis

Simulation-only post-mortem for PINN integration failures (Phase 38).

## Failure modes tracked

| Mode | Signal | Module |
|:-----|:-------|:-------|
| Physics inconsistency | High PVR on rollout | `pinn/rollout.py` |
| Shield over-intervention | SIR > 50%, policy agreement < 30% | `safety/physics_shield.py` |
| Uncertainty override loop | Override rate > 40% | `safety/uncertainty_shield.py` |
| Reconstruction drift | RMSE ↑ under partial obs | `pinn/state_reconstruction.py` |
| Mortality regression | Variant C/E worse than A | `results/pinn/main_benchmark.json` |

## Expected negative results (honest reporting)

Per canonical ELIXIR baseline:

- RC-Safe-PPO (41.6%) **underperforms** heuristic (58.0%) @ R0 full — PINN must not obscure this.
- RC-Safe-PPO++ ablation was negative @ R0 full — PINN additions may similarly fail.

## Diagnostic workflow

1. Run `experiments/pinn/evaluate_pinn.py` — check `physics_validation.json`
2. Compare variants A–E in `main_benchmark.json`
3. Inspect robustness grid `robustness.json` for interaction effects (resource × observation)
4. If mortality worsens but PVR improves → **Case B** (Phase 40)

## Trajectory-level analysis

Reuse `experiments/hardening/trajectory_failure_analysis.py` patterns; filter episodes where shield intervened >50% of steps.

## Regenerate

```powershell
cd c:\ELIXER\ELIXER
python experiments/pinn/evaluate_pinn.py
python -m experiments.run_experiment --config config/elixir_pinn/pinn_full.yaml
```

Evidence written to `results/pinn/` after pipeline execution.
