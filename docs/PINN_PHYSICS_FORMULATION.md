# PINN Physics Formulation

ELIXIR-PINN uses **constraint-based physics residuals** — no invented PDEs.

## Combined transition

```
f_PINN(s, a) = clip( f_DT(s, a) + Δf_θ(s, a) )
```

- f_DT: `SimulatorTransition` wrapping `TraumaDigitalTwin`
- Δf_θ: `ResidualTransitionModel` (MLP, 12-dim output)

## Loss (pinn/physics.py)

```
L_PINN = λ_data L_data + λ_phys L_phys + λ_boundary L_boundary + λ_consistency L_consistency
```

Default weights: data=1.0, phys=0.25, boundary=0.5, consistency=0.25.

### L_data

MSE between predicted and simulator next state.

### L_phys

Penalties from `physics_residual_loss`:

- Lactate cannot drop >5 units per step without justification
- BP change bounded to 80 mmHg per step (hemodynamic inertia)
- Boundary penalty on predicted state

### L_boundary

Squared violation of `PhysiologicalBounds` (matches env observation limits).

### L_consistency

MSE between simulator transition and PINN prediction.

## Documented constraints (pinn/constraints.py)

| Constraint | Justification |
|:-----------|:--------------|
| Non-negative lactate, blood_loss | Physical positivity |
| SpO2 ≤ 100% | Saturation ceiling |
| mortality_risk ∈ [0, 1] | Risk score semantics |
| Box bounds per state dim | Matches `trauma_env` observation_space |

## Physics violation rate (PVR)

Fraction of transitions failing positivity, bounds, or monotonicity checks — reported in `pinn/rollout.py` and validation JSON.

## Ablation

`experiments/pinn/run_ablation.py` compares physics-informed vs `PureNeuralTransitionModel` at matched architecture/budget.
