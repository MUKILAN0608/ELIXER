# ELIXIR-PINN Architecture Audit

Audit date: repository inspection for PINN integration. Simulation-only system.

## Transition pipeline (existing ELIXIR)

```
state (12-dim, TraumaDigitalTwin)
  → observation (+ optional masking / transformer stack)
  → AdaptiveSafePPO policy
  → hierarchical safety controller
  → resource feasibility filter (env/constraints.py)
  → simulator step (digital_twin.py)
  → reward (rl/reward.py)
  → next state
```

## PINN insertion points (new)

| Stage | Module | Role |
|:------|:-------|:-----|
| Offline training | `pinn/model.py` | Learn Δf_θ on simulator transitions |
| Partial obs | `pinn/state_reconstruction.py` | Estimate ŝ_t from history |
| Eval wrapper | `pinn/policy_wrappers.py` | Variants B/C at benchmark time |
| Uncertainty | `pinn/uncertainty.py` | MC dropout on residual |
| Physics shield | `safety/physics_shield.py` | Filter actions via A_physics |
| Uncertainty shield | `safety/uncertainty_shield.py` | Risk = mortality + λ_u·U |

## Design constraints (detail.tex)

1. **Simulator remains primary environment** — PINN is auxiliary; no replacement of `TraumaDigitalTwin`.
2. **Residual form:** f_PINN = f_DT + Δf_θ (`pinn/residual.py`, `pinn/model.py`).
3. **No architecture zoo** — PINN serves reconstruction, physics consistency, uncertainty, shielding only.
4. **RC-Safe-PPO checkpoint preserved** — `models/resource_aware_mixed/adaptive_safe_ppo.zip`.

## Existing components reused

- `simulator/digital_twin.py` — f_DT ground truth
- `rl/algorithms/adaptive_safe_ppo.py` — base policy loading
- `experiments/benchmark.py` — evaluation harness
- `experiments/env_factory.py` — resource + observation constraints
- `safety/hierarchical.py` — unchanged training-time safety

## Experiment dispatch

New study types in `experiments/pinn/studies.py`:

- `pinn_train`, `pinn_physics_validation`, `pinn_physics_ablation`
- `elixir_pinn_benchmark`, `pinn_robustness`, `elixir_pinn_pipeline`

## Files added

```
pinn/          — core PINN package
safety/        — physics_shield.py, uncertainty_shield.py
experiments/pinn/
config/elixir_pinn/
publication/generate_pinn_results.py
results/pinn/
```

## Not modified

Canonical main-track results under `results/neurips_main_track_20260822_165906/`.
