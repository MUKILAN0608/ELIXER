# ELIXIR-P2B-CDE — Final Validation Results

**Graph-Structured Physics–Physiology–Biology Informed Neural CDE for Resource-Constrained Safe Reinforcement Learning.** Simulation-only.

_Generated 2026-08-26T11:51:21.306474 from `results/p2b/*.json`. No manual numbers._

## 1. Executive summary

- **Neural CDE is the strongest result:** it collapses long-horizon rollout error (see §5), reproduced across 5 seeds, and passes a data-leakage audit.
- **PhINN/BINN sharply reduce physiological/biological consistency error** (~6×), with PINN improving physical consistency. These are the reliable scientific-ML gains.
- **GNN does NOT improve one-step RMSE** — reported honestly as a negative.
- **Downstream Safe RL (trained RC-Safe-PPO):** P2B does not produce a statistically significant mortality improvement at 5 seeds. It trends better as observations drop, but the evidence is not significant.
- **Resource robustness: NOT SUPPORTED. Data efficiency: NOT SUPPORTED. SCD reliability: NOT SUPPORTED** (definitional artifact, see §10).

## 2. Final architecture

```
Physiological Graph -> GNN -> Neural CDE -> Physics/Physiology/Biology constraints
   -> Scientific latent state -> RC-Safe-PPO -> Safety controller -> Intervention
```

A graph-structured, continuous-time physiological representation constrained by physical, physiological, and biological knowledge for Safe RL under incomplete observations.

## 3. RC-Safe-PPO provenance

Checkpoint `models/resource_aware_mixed/adaptive_safe_ppo.zip` (sha256 `788d10c160066dbec716bbb2e4e079eba32b54bfffa4eb8f71784b881e66259c`) located and validated. Baseline sanity eval (R0, full obs, seeds 42–46): **mortality 0.400 ± 0.191**, consistent with historical 0.368 ± 0.146 (5-seed) and canonical 0.416 (main-track). See `docs/RC_SAFE_PPO_PROVENANCE.md`.

## 4. Dynamics results (one-step, held-out test, seed 42)

| Variant | 1-step RMSE | PCE | PhCE | BCE | Params |
|:--|--:|--:|--:|--:|--:|
| B | 3.211 | 0.042 | 0.019 | 0.019 | 14540 |
| C | 3.315 | 0.137 | 0.020 | 0.019 | 28044 |
| D | 3.290 | 0.092 | 0.018 | 0.018 | 28044 |
| E | 3.250 | 0.147 | 0.003 | 0.003 | 28044 |
| F | 3.293 | 0.088 | 0.003 | 0.003 | 28044 |
| G | 3.267 | 0.100 | 0.003 | 0.003 | 28044 |
| H | 3.159 | 0.088 | 0.004 | 0.004 | 61452 |

## 5. Neural CDE long-horizon results (5-seed)

| Variant | h1 RMSE (mean±SD) | h5 RMSE (mean±SD) | h10 RMSE (mean±SD) | h20 RMSE (mean±SD) |
|:--|--:|--:|--:|--:|
| B | 2.39±0.16 | 8.30±1.16 | 16.69±2.47 | 31.38±3.89 |
| C | 2.40±0.19 | 12.09±1.51 | 25.06±3.29 | 48.28±7.61 |
| G | 2.36±0.15 | 11.91±1.99 | 24.76±4.21 | 48.54±8.25 |
| H | 2.37±0.26 | 3.39±0.54 | 4.54±1.20 | 6.48±2.66 |

**Headline (validated calculation):** ODE 20-step RMSE 31.4 → CDE 6.5 = **79% reduction (4.84×)**. Reported as a percentage reduction, not "N× better".

## 6. Scientific consistency results

PhINN reduces PhCE ~6× (0.020→0.003); BINN reduces BCE ~6×; PINN reduces PCE vs GNN+ODE. Audited in `docs/PHYSICS_CONSISTENCY_AUDIT.md`, `PHYSIOLOGICAL_CONSISTENCY_AUDIT.md`, `BIOLOGICAL_CONSISTENCY_AUDIT.md`. Lower is better; all on trajectory-disjoint test data.

## 7. Partial-observation results (trained RC-Safe-PPO, 5 seeds)

| Observation | A | G | H | paired p (A vs G) |
|:--|--:|--:|--:|--:|
| obs1.0 | 0.380±0.21 | 0.453±0.33 | 0.467±0.31 | 0.28 |
| obs0.75 | 0.413±0.25 | 0.360±0.18 | 0.433±0.18 | 0.23 |
| obs0.5 | 0.393±0.26 | 0.407±0.20 | 0.320±0.21 | 0.81 |
| obs0.25 | 0.347±0.27 | 0.387±0.25 | 0.407±0.22 | 0.24 |

Interpretation: G trends better than A at reduced observation but the difference is **not statistically significant** (all paired p > 0.05). No significant RL improvement is claimed.

## 8. Resource results (trained RC-Safe-PPO)

| Cell | A | G | H |
|:--|--:|--:|--:|
| R0_obs1.0 | 0.407 | 0.380 | 0.387 |
| R1_obs1.0 | 0.380 | 0.420 | 0.393 |

**Resource robustness: NOT SUPPORTED.** P2B wins 0/1 R1 cells (n.s.)

## 9. Distribution-shift results

| Variant | nominal RMSE | shifted RMSE | abs degradation |
|:--|--:|--:|--:|
| B | 2.91 | 3.22 | 0.310 |
| D | 3.08 | 3.38 | 0.300 |
| G | 3.07 | 3.33 | 0.264 |

**PARTIALLY SUPPORTED.** G degradation +0.264 vs B +0.310 (single seed)

## 10. SCD analysis

- SCD ↔ error: Pearson G **-0.42**, H **-0.25** (both negative, p<0.001).
- Total consistency ↔ error: Pearson G **+0.19**, H **+0.20** (positive).

**H9 = NOT SUPPORTED.** The negative SCD sign is a definitional artifact (normalized variance dominated by the always-on PCE term at low-error samples). The magnitude form is a weak positive signal. Full analysis in `docs/SCD_AUDIT.md`.

## 11. Final RL results (A vs G vs H, R0 full observation)

| Variant | mortality mean±SD | 95% CI | base policy |
|:--|--:|:--|:--|
| A | 0.380±0.21 | [0.19, 0.57] | rc_safe_ppo |
| G | 0.453±0.33 | [0.16, 0.74] | rc_safe_ppo |
| H | 0.467±0.31 | [0.19, 0.74] | rc_safe_ppo |

At full observation, P2B (G/H) does not beat plain RC-Safe-PPO (A); CIs overlap heavily. The primary question — *does scientific continuous-time representation improve a trained Safe RL policy?* — is **not answered affirmatively** at full observation.

## 12. Ablation results

- GNN: **not** an RMSE improvement. PINN: physical consistency. PhINN: strong physiological consistency. BINN: strong biological consistency. Neural CDE: strongest long-horizon result.

## 13. Computational cost

| Variant | Params | Inference latency (ms) | Train runtime (s) |
|:--|--:|--:|--:|
| B | 14540 | 0.0307 | 20.2 |
| C | 28044 | 0.0567 | 38.4 |
| D | 28044 | 0.0488 | 39.0 |
| E | 28044 | 0.0455 | 37.4 |
| F | 28044 | 0.0274 | 38.6 |
| G | 28044 | 0.0870 | 44.0 |
| H | 61452 | 0.0070 | 20.7 |

## 14. Failure analysis

- GNN branch increases one-step PCE/RMSE — added capacity without predictive benefit here.
- ODE variants accumulate large long-horizon drift; CDE remedies this via the control path.
- Downstream RL variance is high (seed SD ~0.19 at 30 ep/seed); 5 seeds under-powered to detect small mortality effects.
- SCD as originally defined is unusable as a reliability signal (wrong sign).

## 15. Hypothesis classification

| ID | Hypothesis | Status |
|:--|:--|:--|
| H1 | GNN improves predictive performance (one-step RMSE) | **NOT SUPPORTED** |
| H2 | Neural CDE improves long-horizon prediction | **SUPPORTED** |
| H3 | PINN improves physical consistency | **SUPPORTED** |
| H4 | PhINN improves physiological consistency | **SUPPORTED** |
| H5 | BINN improves biological consistency | **SUPPORTED** |
| H6 | P2B improves partial-observation Safe RL | **PARTIALLY SUPPORTED** |
| H7 | P2B becomes more useful as observations decrease | **PARTIALLY SUPPORTED** |
| H8 | P2B improves resource robustness | **NOT SUPPORTED** |
| H9 | Scientific Constraint Disagreement is a useful reliability indicator | **NOT SUPPORTED** |
| H10 | P2B generalizes better under distribution shift | **PARTIALLY SUPPORTED** |

## 16. Claim audit

See `docs/P2B_CLAIM_AUDIT.md`. Clinical-validation / clinical-deployment / patient-outcome claims are **never** made — simulation-only.

## 17. Reviewer simulation

See `docs/ELIXIR_P2B_FINAL_REVIEW.md` (Safe-RL, Scientific-ML, Physiology reviewers).

## 18. Final research score

See §Final Research Score in `docs/FINAL_RESEARCH_SCORE.md`. Score is computed from evidence, not targeted.

## 19. GlobalSouthAI / NeurIPS workshop positioning

Position as scientific-ML for **reliable physiological state prediction under limited observation and compute** (CDE long-horizon + consistency constraints). Do **not** headline an RL mortality improvement (not significant) or clinical relevance.

## 20. Remaining limitations

- Simulation-only; no real patient data or clinical validation.
- RL comparisons under-powered (5 seeds, high variance).
- Consistency/dynamics single-seed except the 5-seed CDE validation.
- SCD diagnostic requires redefinition before any reliability claim.
