# ELIXIR Evaluation Pre-Registration

**Protocol version:** 1.0  
**Date:** 2026-08-22  
**Status:** Active — supersedes informal benchmark claims

---

## 1. Research question

> How robustly does safety-constrained RL perform under resource scarcity and partial observability in a trauma simulation?

## 2. Primary hypotheses (pre-specified)

| ID | Hypothesis | Primary metric |
|:---|:-----------|:---------------|
| H1 | ASP mortality < random mortality | mortality_rate (multiseed mean) |
| H2 | ASP mortality < rule-based heuristic | mortality_rate (multiseed mean) |
| H3 | Resource scarcity increases mortality monotonically | mortality_rate by regime R0→R2 |
| H4 | Safety controller reduces mortality | ablation A vs D |
| H5 | Resource-aware training improves R1/R2 vs full-resource training | mortality at R1/R2 (Model B/C vs A) |

## 3. Evaluation protocol (fixed)

| Parameter | Value |
|:----------|:------|
| Checkpoint (Model A) | `adaptive_safe_ppo_250000_steps.zip` |
| Multiseed seeds | 42, 123, 2026, 3407, 7777 |
| Episodes (studies) | 50 |
| Episodes (benchmark) | 100 |
| Max steps | 120 |
| Safety at eval | Hierarchical controller ON (benchmark layer) |
| Observation masking | `derived` mode, `unknown` fill (primary) |
| Confidence intervals | Wilson (mortality), bootstrap n=2000 |

## 4. Exclusion criteria for claims

Results are **excluded** from primary claims if:

- Single seed only (except exploratory tables)
- Random masking without derived-mode validation
- Safety applied twice (env + benchmark)
- Checkpoint observation dimension mismatch
- Training/eval resource regime mismatch without labeling as Model A

## 5. Claim classification rules

| Status | Criterion |
|:-------|:----------|
| SUPPORTED | Multiseed or ablation confirms, p < 0.05 or >5 pp effect |
| PARTIALLY SUPPORTED | Directionally correct, single-seed or small effect |
| NOT SUPPORTED | Evidence contradicts or out of scope |

## 6. Studies included in primary analysis

1. Multiseed benchmark  
2. Resource constraints (R0/R1/R2)  
3. Safety ablation (A–D)  
4. Resource-aware eval (Model A/B/C) — when checkpoints exist  
5. Observation mask validation (derived mode)

## 7. Studies excluded from primary claims

- Component ablation (quantum/hybrid) — experimental, architecture-sensitive  
- Cross-scenario on mild trauma (ceiling effects)  
- Counterfactual — exploratory only  

## 8. Analysis plan

1. Report multiseed mean ± CI for mortality, violations, organ damage  
2. Classify claims via `scripts/generate_research_report.py`  
3. Compare Model A/B/C on R0/R1/R2 when resource-aware training complete  
4. No post-hoc exclusion of seeds  

## 9. Registration amendment log

| Date | Change |
|:-----|:-------|
| 2026-08-22 | Initial registration; corrected 1% mortality protocol error |

---

*Amendments must be logged before running new primary analyses.*
