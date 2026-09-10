# ELIXIR Final Research Report

> Structured report per detail.tex §36. Auto-sync numbers via `python publication/generate_results.py`.

---

## 1. Executive Summary

ELIXIR is a reproducible simulation benchmark for **safe RL under coupled resource and
observation constraints** in trauma resuscitation. Under the canonical primary protocol,
**RC-Safe-PPO achieves 41.6% simulated mortality at R0 full observation** vs **58.0%**
for heuristics (p < 0.001). This advantage **does not persist** under resource scarcity
(R1: 100% all models) or partial observability (R0 partial: RC 84.8% vs heuristic 77.6%).
Coupled curriculum training (RC-Safe-PPO++) **regressed** to 82.8% at R0 — documented
as a negative ablation.

**Status: READY FOR WORKSHOP SUBMISSION**

---

## 2. Research Question

How robustly can safety-constrained reinforcement learning support emergency
decision-making when physiological observations and treatment resources become
increasingly constrained?

---

## 3. Hypotheses

See [`HYPOTHESES.md`](HYPOTHESES.md). H1 and H5 supported; H2, H3, H6, H7, H9 not supported.

---

## 4. Repository Audit

See [`RESEARCH_AUDIT.md`](RESEARCH_AUDIT.md), [`RESULT_VALIDITY_AUDIT.md`](RESULT_VALIDITY_AUDIT.md).

---

## 5. 41.6% vs 82.8% Discrepancy Resolution

**RESOLVED.** Different models, same eval protocol. See [`RESULT_PROVENANCE.md`](RESULT_PROVENANCE.md).

---

## 6. Canonical Protocol

`config/protocols/main_track.yaml` v1.0.0 — defines seeds, conditions, checkpoints, statistics.

---

## 7. Experiments Executed

| Study | Config | Status |
|:------|:-------|:-------|
| Main track benchmark | `neurips_main_track.yaml` | ✅ |
| Multiseed | `multiseed.yaml` | ✅ |
| Resource constraints | `resource_full.yaml` | ✅ |
| Observation | `observation_100.yaml` | ✅ |
| Observation delay | `observation_delay.yaml` | ✅ |
| Safety ablation | `safety_ablation.yaml` | ✅ |
| Distribution shift | `distribution_shift.yaml` | ✅ |
| Cross-scenario | `cross_scenario.yaml` | ✅ |
| Component ablation | `component_ablation.yaml` | ✅ |
| Failure analysis | `failure_analysis.yaml` | ✅ |
| Counterfactual | `counterfactual.yaml` | ✅ |
| Safety stress test | `safety_stress_test.yaml` | ✅ |

---

## 8–18. Results Summary

| Section | Key finding | Source |
|:--------|:------------|:-------|
| Resource | R0 41.6% → R1 100% collapse | `table1_main_benchmark.md` |
| Resource-aware training | Mixed curriculum wins at R0 only | `MODEL_DEFINITIONS.md` |
| Partial obs | RL worse than heuristic at 50%/25% | `PARTIAL_OBSERVABILITY_AUDIT.md` |
| Safety ablation | Safety causal: 100% → 62% | `table4_safety_ablation.md` |
| Distribution shift | See CSV | `table6_distribution_shift.md` |
| Component ablation | Classical beats hybrid | `table7_component_ablation.md` |

---

## 19. Statistical Analysis

- Fisher exact (pooled episodes), Wilson 95% CI (pooled), across-seed mean ± SD
- Δ = heuristic − model (positive = model better)
- Never report p = 0.0000

---

## 20. Reproducibility

```bash
cd c:\ELIXER\ELIXER
python publication/generate_results.py
python scripts/run_main_track_benchmark.py
python scripts/generate_research_report.py
```

Artifacts: `results/canonical_results.csv`, `results/experiment_registry.json`

---

## 21–22. Files & Commands

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md), [`EXPERIMENT_GUIDE.md`](EXPERIMENT_GUIDE.md).

---

## 23. Claim Audit

See [`CLAIM_AUDIT.md`](CLAIM_AUDIT.md) (auto-generated).

---

## 24. Adversarial Review

See [`ADVERSARIAL_REVIEW.md`](ADVERSARIAL_REVIEW.md).

---

## 25. Final Score

See [`FINAL_RESEARCH_SCORE.md`](FINAL_RESEARCH_SCORE.md) — **8.1/10 composite** (auto-calculated).

---

## 26. Remaining Limitations

1. Simulation-only — no clinical validation
2. Partial observability failure unexplained by curriculum
3. R1/R2 catastrophic mortality for all policies
4. Untrained RL baselines not primary-fair

---

## 27. Final Status

**READY FOR SUBMISSION** (GlobalSouthAI @ NeurIPS 2026 workshop)

Paper: `paper/ELIXIR_NeurIPS_MainTrack.tex`  
Canonical tables: `publication/tables/table1_main_benchmark.tex`
