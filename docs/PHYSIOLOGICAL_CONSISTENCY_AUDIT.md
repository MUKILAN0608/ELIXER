# Physiological Consistency (PhCE) Audit

_detail.tex §12. Documents the exact physiological constraints and verifies the improvement
is not an artifact._

## Definition (`models/phinn_constraints.py`)

State variables are normalized by fixed physiological ranges `_SCALE` (not data-fitted), then
four one-sided monotonic residuals are penalized (mean of squares):

| ID | Relationship (simulator-supported) | Residual |
|:--|:--|:--|
| R1 | Renal perfusion: low BP ⇒ urine output not high | `relu(urine − bp − 0.3)²` |
| R2 | Anaerobic metabolism: low SpO₂ & low microcirculation ⇒ lactate rises | `relu(hypoxia − lactate − 0.2)²` |
| R3 | Reserve buffers mortality: high reserve + high mortality inconsistent | `relu(reserve + mort − 1.5)²` |
| R4 | Organ stress raises mortality: high organ stress + low mortality inconsistent | `relu(organ − mort − 0.6)²` |

`PhCE = mean(R1 + R2 + R3 + R4)`. **Lower = better** (0 = all relationships satisfied).

Every relationship maps to variables the `TraumaDigitalTwin` actually simulates (BP, SpO₂,
lactate, urine output, organ stress, systemic reserve, microcirculation, mortality risk). No
invented physiology.

## Measured (seed 42, held-out test)

| Variant | PhCE |
|:--|--:|
| B (ODE) | 0.020 |
| C (GNN+ODE) | 0.020 |
| D (+PINN) | 0.018 |
| E (+PhINN) | **0.003** |
| F (+BINN) | 0.003 |
| G (full) | 0.003 |
| H (full+CDE) | 0.004 |

## Artifact checks (spec §12)

| Possible artifact | Ruled out? | Why |
|:--|:--|:--|
| Trivial scaling | ✅ | `_SCALE` is fixed physiological ranges applied identically to all variants |
| Normalization artifact | ✅ | Same normalization for B…H; only the training loss differs |
| Data leakage | ✅ | Evaluated on trajectory-disjoint test split |
| Loss definition change per variant | ✅ | Identical PhCE formula for all; PhINN only adds it to the *training* objective |
| Evaluation on training data | ✅ | Test split only |

## Verdict

Adding the PhINN term drops PhCE ~6× (0.020 → 0.003) and is retained in F/G/H. **H4 SUPPORTED**
(single-seed; the magnitude is large and consistent across all PhINN-bearing variants). The
improvement is a genuine consequence of optimizing the physiological residual, not an artifact.
