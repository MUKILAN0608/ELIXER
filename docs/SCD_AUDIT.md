# SCD Audit — Scientific Constraint Disagreement (H9)

_detail.tex §14. The spec explicitly forbids labeling H9 SUPPORTED until the negative
correlation is understood. This audit resolves it._

## Exact definition (`models/scientific_dynamics.py`)

```
SCD = Var( [PCE, PhCE, BCE] / mean([PCE, PhCE, BCE]) )
```

SCD is the **normalized variance** (squared coefficient of variation) of the three
consistency errors — a measure of *relative dispersion / disagreement*, **not magnitude**.

- Range: ≥ 0. SCD = 0 iff PCE = PhCE = BCE (perfect agreement).
- High SCD ⇒ one constraint error dominates the others.

## Measured correlations (test split, seed 42; n = 543 for G, 824 for H)

| Variant | SCD ↔ error (Pearson) | Spearman | 95% CI | perm p |
|:--|--:|--:|:--|--:|
| G | **−0.422** | −0.163 | (−0.559, −0.293) | <0.001 |
| H | **−0.248** | −0.192 | (−0.346, −0.156) | <0.001 |

| Variant | **Total** consistency (PCE+PhCE+BCE) ↔ error | Spearman | 95% CI | perm p |
|:--|--:|--:|:--|--:|
| G | **+0.195** | — | — | 0.001 |
| H | **+0.196** | — | — | <0.001 |

## Root cause of the negative sign

- PCE contains an **always-on** definitional term (shock-index identity `hr/bp`), so PCE > 0 on
  virtually every sample.
- PhCE and BCE are **one-sided hinge penalties** that are exactly **0** whenever the physiological
  / biological relationships are satisfied — which is most low-error samples.
- On a low-error sample the triple is ≈ `[PCE>0, 0, 0]` → high relative dispersion → **high SCD**.
- On a high-error sample all three tend to fire → more balanced → **low SCD**.

Hence SCD is *anti-correlated* with error **by construction**, not because "disagreement predicts
reliability." The alternative **magnitude** metric (sum of the three errors) correlates
**positively** with prediction error (r ≈ +0.20, significant), which is the direction a reliability
signal should have — though the effect is weak.

## Verdict

| Claim | Label |
|:--|:--|
| "SCD (as defined) is a useful reliability indicator; higher disagreement ⇒ less reliable" | **NOT SUPPORTED** (sign is reversed and it is a definitional artifact) |
| "Total scientific consistency error is a weak positive reliability signal" | **WEAKLY SUPPORTED** (r ≈ +0.20, p < 0.01, but small effect) |

**H9 → NOT SUPPORTED.** The SCD diagnostic must be redefined (use magnitude, or make PhCE/BCE
two-sided) before any reliability claim. This is reported as an honest negative result; the
automatic "H9 SUPPORTED" classification is **rejected**.
