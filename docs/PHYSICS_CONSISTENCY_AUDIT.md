# Physics Consistency (PCE) Audit

_detail.tex §11. Documents the exact PCE formula and direction._

## Definition (`models/pinn_constraints.py`)

PCE is computed on predicted states `s` (shape N×12):

```
PCE = mean( shock_residual + boundary_residual )

shock_residual  = ( s.shock_index − s.hr / max(s.bp, 1) )^2      # definitional identity
boundary_residual = mean( relu(LOW − s)^2 + relu(s − HIGH)^2 )   # physiological box bounds
```

- `shock_index` is definitionally `hr / bp` in the simulator, so this residual measures whether
  the learned dynamics respect that identity.
- `LOW`/`HIGH` are the env observation-space bounds (12-dim).

**Direction: lower PCE = better** (zero = perfectly consistent). Confirmed by construction
(sum of squared non-negative residuals).

## Measured (seed 42, held-out test)

| Variant | PCE |
|:--|--:|
| B (ODE) | 0.042 |
| C (GNN+ODE) | 0.137 |
| D (+PINN) | 0.093 |
| E (+PhINN) | 0.147 |
| F (+BINN) | 0.088 |
| G (full) | 0.100 |
| H (full+CDE) | 0.088 |

## Interpretation

- **PINN reduces PCE relative to GNN+ODE** (D 0.093 < C 0.137) → H3 SUPPORTED (single-seed).
- Note GNN alone (C) *raises* PCE vs plain ODE (B) — a real negative for the GNN branch.
- The physics_violation_rate metric (hard bound violations) is reported separately in
  `constraint_metrics.json`.

## Not a trivial artifact

- Computed on the **test split** (trajectory-disjoint from training).
- Same formula applied identically to all variants; no per-variant loss redefinition.
- The shock-index identity is a simulator fact, not a fitted relationship.
