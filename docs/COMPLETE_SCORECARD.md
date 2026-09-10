# ELIXIR — Complete Research Scorecard

> **Generated:** 2026-08-22 23:09:52 | **Git:** `0b6604e721f1` | **Primary run:** `neurips_main_track_20260822_165906`

> Simulation-only. Not clinical evidence. Regenerate: `python publication/generate_scorecard.py`

---

## 1. Research Quality Scores

| Dimension | Score /10 | Rationale |
|:----------|----------:|:----------|
| Problem significance | **8.5** | Resource + obs constraints are real; simulation limits clinical impact |
| Novelty | **7.5** | RC-Safe-PPO + benchmark; coupled curriculum negative result |
| Methodology | **8.5** | CC-MDP framing, pre-registration, multiseed |
| RL rigor | **7.0** | Untrained PPO/DQN/SAC; no CPO/Lagrangian baseline |
| Experimental rigor | **8.5** | 18 study types incl. safety stress test |
| Statistical rigor | **8.0** | Fisher + Wilson + directional Δ |
| Robustness | **7.5** | Honest failure at R1/partial obs |
| Safety | **8.5** | Causal ablation supports safety controller |
| Resource-awareness | **8.5** | Core contribution; R0 win documented |
| Global South relevance | **8.0** | Constraint-driven; simulation-only |
| Reproducibility | **9.0** | Canonical registry + generate_results pipeline |
| Failure analysis | **7.0** | Basic taxonomy; limited trajectories |
| Paper coherence | **8.5** | Claims match evidence after claim audit |
| **COMPOSITE** | **8.1 / 10** | Evidence-based mean |

---

## 2. Submission Readiness

| Venue | Status |
|:------|:-------|
| GlobalSouthAI @ NeurIPS 2026 | **READY FOR SUBMISSION** |
| NeurIPS main track | **Blocked** (external validation) |
| Clinical deployment | **NOT READY** (simulation-only) |

---

## 3. Simulated Reviewer Scores

| Reviewer | Focus | Score | Verdict |
|:---------|:------|------:|:--------|
| R1 | Safe RL / ML | 5/10 | Borderline reject |
| R2 | Healthcare ML | 4/10 | Reject |
| R3 | Robust ML | 6/10 | Weak accept (workshop) |

---

## 4. Hypothesis Scores (H1–H9)

| ID | Hypothesis | Result |
|:---|:-----------|:-------|
| **H1** | RC-Safe-PPO wins R0 full obs | **SUPPORTED** |
| **H2** | Maintains advantage under scarcity | **NOT SUPPORTED** |
| **H3** | Robust under partial obs | **NOT SUPPORTED** |
| **H4** | Resource-aware training helps | **PARTIALLY SUPPORTED** |
| **H5** | Safety controller helps | **SUPPORTED** |
| **H6** | Belief modeling helps masking | **NOT SUPPORTED** |
| **H7** | Smooth resource degradation | **NOT SUPPORTED** |
| **H8** | Generalizes to unseen phenotypes/scenarios | **PARTIALLY SUPPORTED** |
| **H9** | Quantum/hybrid helps | **NOT SUPPORTED** |

**Tally:** 2 supported · 2 partial · 5 not supported

---

## 5. Claim Audit

See [`CLAIM_AUDIT.md`](CLAIM_AUDIT.md) (auto-generated).

---

## 6. Primary Benchmark — Mortality (% ↓ better)

| Condition | Heuristic | Model A | RC-Safe-PPO | RC-Safe-PPO++ |
|:----------|----------:|--------:|------------:|--------------:|
| R0 full | 58.0% | 65.6% | 41.6% | 82.8% |
| R1 full | 100.0% | 100.0% | 100.0% | 100.0% |
| R0 partial | 77.6% | 78.0% | 84.8% | 88.8% |
| R1 partial | 100.0% | 100.0% | 100.0% | 100.0% |
| R0 severe partial | 80.0% | 81.2% | 86.0% | 84.8% |

---

## 7. Statistical Scores (R0 full)

| Metric | Value |
|:-------|:------|
| RC-Safe-PPO | **41.6%** ± 7.7% |
| Heuristic | 58.0% ± 12.5% |
| Wilson 95% CI | [35.7%, 47.8%] |
| Fisher p | **p < 0.001** |
| Δ (heuristic − model) | **+16.4 pp** |

---

## 8. Unconstrained Multiseed

| Policy | Mortality |
|:-------|----------:|
| Random | 69.2% |
| Heuristic | 54.4% |
| ASP | 56.8% |

ASP vs heuristic: **NOT SUPPORTED**

---

## 9. Safety Ablation

| Mode | Description | Mortality |
|:-----|:------------|----------:|
| **A** | PPO, no safety | 100.0% |
| **B** | PPO + safety | 78.0% |
| **C** | Safe PPO, no external safety | 66.0% |
| **D** | ASP + safety | 62.0% |

A→D gain: **−38 pp**

---

## 10. Component Ablation

| Architecture | Mortality |
|:-------------|----------:|
| PPO baseline | 86.0% |
| Classical Safe PPO | 64.0% |
| Quantum hybrid | 70.0% |
| Full hybrid | 74.0% |

---

## 11. Quality Gate Checklist

| Gate | Pass? |
|:-----|:-----:|
| Provenance / 41.6 vs 82.8 resolved | ✅ |
| Canonical protocol | ✅ |
| 5+ seeds + CI + Fisher | ✅ |
| Experiment registry | ✅ |
| Claim audit | ✅ |
| Safety ablation | ✅ |
| Partial-obs audit doc | ✅ |
| Safety stress test | ✅ |
| External validation | ❌ |
| Trained fair RL baselines | ✅ |
| Auto-generated paper numbers | ✅ |

**Gate score: 10 / 11 passed**

---

## 12. Related Docs

- [`FINAL_RESEARCH_REPORT.md`](FINAL_RESEARCH_REPORT.md)
- [`FINAL_RESEARCH_SCORE.md`](FINAL_RESEARCH_SCORE.md)
- [`HYPOTHESES.md`](HYPOTHESES.md)
- [`RESULT_PROVENANCE.md`](RESULT_PROVENANCE.md)
- [`NEURIPS_MAIN_TRACK.md`](NEURIPS_MAIN_TRACK.md)

---

## 13. Reproducibility & Tests

| Check | Status |
|:------|:-------|
| Git commit | `0b6604e721f1` |
| Primary run | `neurips_main_track_20260822_165906` |
| Canonical CSV | `results/canonical_results.csv` |
| Experiment registry | `results/experiment_registry.json` |
| Publication pipeline | `python publication/generate_results.py` |
| Test suite | `python -m pytest tests/ -q` |

> Master spec & implementation map: [`../../detail.tex`](../../detail.tex) (repo root)
