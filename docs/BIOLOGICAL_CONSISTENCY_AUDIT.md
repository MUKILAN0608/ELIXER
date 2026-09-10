# Biological Consistency (BCE) Audit

_detail.tex §13. Documents the biological graph, relationships, formulation, and provenance._

## Biological graph (`configs/biological_graph.yaml`)

Higher-level biological nodes aggregate physiological groups; a directed cascade encodes
monotonic priors:

```
circulation → oxygen_transport → metabolic_response → organ_function → survival_state
systemic_reserve → survival_state
```

Node → representative state-index mapping (`models/binn_constraints.py`):

| Biological node | State indices |
|:--|:--|
| circulation | bp(0), hr(1), shock(10), blood_loss(4), micro(9) |
| oxygen_transport | spo2(2), blood_loss(4), micro(9) |
| metabolic_response | lactate(3) |
| organ_function | urine(6), gcs(5), organ_stress(7) |
| systemic_reserve | reserve(8) |
| survival_state | mortality_risk(11) |

## Definition

`BCE = mean(p1 + p2 + p3)` with one-sided monotonic-prior residuals:

| ID | Prior | Residual |
|:--|:--|:--|
| p1 | Worse metabolism (↑lactate) ⇒ survival risk not low | `relu(metabolic − risk − 0.4)²` |
| p2 | Worse organ function (↑organ stress) ⇒ risk not low | `relu(organ_stress − risk − 0.5)²` |
| p3 | More systemic reserve ⇒ lower risk | `relu(reserve + risk − 1.5)²` |

**Lower = better.** All priors are traceable to `biological_graph.yaml`; **no invented
biological mechanisms** — these are monotonic directional priors over simulator variables,
not mechanistic biochemistry.

## Measured (seed 42, held-out test)

| Variant | BCE |
|:--|--:|
| B (ODE) | 0.020 |
| C (GNN+ODE) | 0.019 |
| D (+PINN) | 0.018 |
| E (+PhINN) | 0.003 |
| F (+BINN) | **0.003** |
| G (full) | 0.003 |
| H (full+CDE) | 0.004 |

## Evaluation protocol / artifact checks

- Test split is trajectory-disjoint; identical BCE formula across all variants.
- Fixed `_SCALE` normalization; only the training loss differs by variant.
- BINN term drops BCE ~6× (0.020 → 0.003). **H5 SUPPORTED** (single-seed, large effect).

## Provenance note

The priors are **directional, soft, and simulation-scoped**. They assert only the *sign* of
dependence (e.g., higher lactate should not coincide with low modeled mortality risk). They are
NOT clinical claims and carry no diagnostic authority — the system is simulation-only.
