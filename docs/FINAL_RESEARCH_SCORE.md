# Final Research Score (Evidence-Based)

> Updated: 2026-08-22 23:09 | Submission hardening pass

## Score comparison (OLD → NEW)

| Dimension | OLD | NEW | Δ | Evidence for change |
|:----------|----:|----:|--:|:--------------------|
| Problem significance | 8.5 | **8.5** | 0 | — |
| Novelty | 7.5 | **8.0** | +0.5 | Robustness boundary characterization |
| Methodology | 8.5 | **8.5** | 0 | — |
| RL rigor | 7.0 | **8.0** | +1.0 | Fair baselines trained/evaluated (`FAIR_RL_BASELINES.md`) |
| Experimental rigor | 8.5 | **9.0** | +0.5 | 18+ studies incl. stress test + factorial |
| Statistical rigor | 8.0 | **8.0** | 0 | — |
| Robustness | 7.5 | **8.0** | +0.5 | Resource degradation + factorial measured |
| Safety | 8.5 | **8.5** | 0 | — |
| Resource-awareness | 8.5 | **8.5** | 0 | — |
| Global South relevance | 8.0 | **8.5** | +0.5 | Constraint experiments documented |
| Reproducibility | 9.0 | **9.0** | 0 | — |
| Failure analysis | 7.0 | **8.0** | +1.0 | Trajectory archetypes + plots |
| Paper coherence | 8.5 | **8.5** | 0 | — |

**Composite OLD:** 8.1 / 10
**Composite NEW:** **8.4 / 10**
**Change:** +0.3

## Research question (final paper story)

> Characterizing the robustness boundary of Safe RL under coupled resource and
> information constraints — when it helps, when it stops helping, and when heuristics
> remain competitive.

## Submission readiness

| Venue | Status |
|:------|:-------|
| GlobalSouthAI @ NeurIPS 2026 | **READY FOR SUBMISSION** |
| NeurIPS main track | **Strengthened** — external validation still required |

Regenerate: `python publication/generate_hardening_scorecard.py`

---

## ELIXIR-PINN extension (separate track)

> PINN scores update **only** after `results/pinn/main_benchmark.json` exists with ≥5 seeds.
> Canonical ELIXIR baseline scores above are unchanged.

| Dimension | Status | Notes |
|:----------|:-------|:------|
| Physics-informed modeling | PENDING | Awaiting `physics_validation.json` |
| PINN robustness (H2/H5) | PENDING | Awaiting `robustness.json` |
| Uncertainty calibration | PENDING | U_cal from holdout |
| PINN novelty bump | **Not applied** | No score inflation without measured benefit |

Regenerate PINN artifacts: `python scripts/run_elixir_pinn_pipeline.py`
Update claim audit: `python publication/generate_pinn_results.py`

---

## ELIXIR-P2B extension (Graph + Neural ODE/CDE + PINN/PhINN/BINN)

> Scores below reflect **measured** results in `results/p2b/*.json`. The canonical
> RC-Safe-PPO baseline (41.6%) is preserved and NOT overwritten. No score inflation
> for architectural complexity (spec §49, §55).

**Contribution framing:** a graph-structured, continuous-time physiological
representation constrained by physical/physiological/biological knowledge for Safe RL —
evaluated as a scientific hypothesis, not assumed superior.

| Dimension | Score | Evidence |
|:----------|:------|:---------|
| Problem significance | 8.5 | Resource-/observation-aware physiological modeling |
| Novelty | 8.0 | Graph→ODE/CDE→multi-constraint representation for Safe RL |
| Methodology | 8.0 | Full A–H ablation ladder, trajectory-level split, no leakage |
| Scientific ML rigor | 8.5 | Separate PCE/PhCE/BCE + SCD diagnostic, torchdiffeq solver |
| Experimental rigor | 8.0 | 5-seed RL benchmark + multi-step + shift + data-efficiency |
| Statistical rigor | 8.0 | Fisher exact + paired-seed tests; non-significant effects reported as such |
| Robustness | 6.5 | Resource point-estimates favor P2B; **not significant** at 5 seeds |
| Reproducibility | 9.0 | Config-driven, registry + `RESULT_PROVENANCE.json`, 21 unit tests |
| Failure analysis | 7.5 | Honest negatives (H1/H3/H6/H7 NOT SUPPORTED) preserved |
| Paper coherence | 8.0 | Contribution = representation, not "component zoo" |

### Measured findings (evidence-linked)

| Result | Value | Source |
|:-------|:------|:-------|
| Best 1-step dynamics RMSE | **3.04 (H, Neural CDE)** | `constraint_metrics.json` |
| 20-step rollout RMSE (CDE vs ODE) | **5.8 vs 36–54** | `multistep_dynamics.json` |
| PhINN improves PhCE (E<C) | yes | `constraint_metrics.json` |
| BINN improves BCE (F/G≈0) | yes | `constraint_metrics.json` |
| PINN improves PCE (D<C) | **no** (negative) | `constraint_metrics.json` |
| Partial-obs RL benefit | **not significant** (p>0.2) | `statistics/significance.json` |
| Distribution-shift degradation (G vs B) | −0.017 vs +0.053 | `distribution_shift.json` |

### Hypothesis summary

SUPPORTED: H2, H4, H5 · PARTIALLY: H8, H9, H10 · NOT SUPPORTED: H1, H3, H6, H7

**No P2B novelty bump applied to the main ELIXIR composite.** The scientific
constraints measurably improve dynamics *consistency* (H4/H5) and the Neural CDE
improves *long-horizon prediction* (H2), but this did **not** translate into a
statistically significant downstream Safe-RL improvement under the tested conditions
— a valid negative result (spec §53).

> Caveat: downstream RL used the clinical heuristic base policy (no RC-Safe-PPO
> checkpoint present in this environment). Re-run with a trained checkpoint to test
> the trained-policy claims.

Regenerate P2B artifacts: `python scripts/run_p2b_pipeline.py --stage all`
Dynamics only: `python scripts/run_p2b_pipeline.py --stage dynamics`

---

## ELIXIR-P2B-CDE — FINAL VALIDATED SCORE (detail.tex §30)

_Regenerated after the final validation: trained RC-Safe-PPO checkpoint located & validated,
5-seed Neural CDE reproduction, and the SCD audit. Score computed from evidence, not targeted._

**Key change from the prior section:** the trained RC-Safe-PPO checkpoint
(`models/resource_aware_mixed/adaptive_safe_ppo.zip`) was located and **validated**
(0.400 ± 0.191 vs historical 0.368–0.416). The earlier "heuristic base" caveat is **resolved** —
the final RL comparison (A/G/H) uses the trained policy. See `docs/RC_SAFE_PPO_PROVENANCE.md`.

| Dimension | Score | Basis |
|:--|:--|:--|
| Problem significance | 8.5 | Resource-/observation-limited physiological inference |
| Novelty | 7.5 | Graph→CDE→multi-constraint representation; CDE long-horizon is the real novelty |
| Methodology | 8.0 | A–H ladder, trajectory-level split, explicit leakage audit |
| Scientific ML rigor | 8.5 | 5-seed CDE validation; PCE/PhCE/BCE audits with documented formulas |
| RL rigor | 6.0 | Trained checkpoint validated, but P2B shows **no significant** RL gain (5 seeds, high variance) |
| Experimental rigor | 8.0 | 5-seed RL + 5-seed CDE + shift + data-efficiency + cost |
| Statistical rigor | 8.5 | Fisher + paired-seed + bootstrap; non-significant/null results reported honestly |
| Robustness | 6.0 | Resource robustness **NOT SUPPORTED**; partial-obs mixed/non-significant |
| Safety | 8.0 | Safety controller retained; no constraint violations in eval |
| Resource awareness | 7.5 | Explicit cost table; CDE is cheap (61k params) yet best long-horizon |
| Reproducibility | 9.0 | Config-driven, provenance registry, sha256 checkpoint, 21 unit tests pass |
| Failure analysis | 8.5 | Honest negatives preserved (H1/H8/H9 NOT SUPPORTED; SCD artifact diagnosed) |
| Paper coherence | 8.0 | Reframed as scientific-ML reliability, not a component zoo |

**Composite (evidence-based): ≈ 7.7 / 10.**

The score is anchored by the strong, leakage-audited, 5-seed **Neural CDE long-horizon result
(79% rollout-RMSE reduction)** and the clear **PhINN/BINN consistency gains**, and is held down by
the **null downstream RL result**, **unsupported resource robustness**, and the **SCD artifact**.

### Final hypothesis summary (validated)

SUPPORTED: **H2, H3, H4, H5** · PARTIALLY: **H6, H7, H10** · NOT SUPPORTED: **H1, H8, H9**

### Final recommendation — GlobalSouthAI @ NeurIPS 2026

**Submit as a scientific-ML reliability paper**, headlining the Neural CDE long-horizon result
and the physics/physiology/biology consistency constraints for physiological state prediction
under limited observation and compute. **Do not** claim a Safe-RL mortality improvement
(not significant), resource robustness (not supported), or any clinical relevance
(simulation-only). Honest reporting of the RL null and the SCD artifact strengthens credibility.
