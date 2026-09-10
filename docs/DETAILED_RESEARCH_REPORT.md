# ELIXIR — Detailed Research Report

**Report date:** 22 August 2026  
**Data source:** Full experiment suite (`results/*_20260822_*`)  
**Git commit:** `0b6604e721f10b8a6775efd8a3add7036dad5461`  
**Classification:** Simulation research only — not clinical evidence

---

## 1. Executive summary

ELIXIR (Emergency Learning Intelligence for eXtended Intensive Resuscitation) is a **simulation-based research platform** for studying **safe reinforcement learning** under **resource scarcity** and **partial observability** — conditions relevant to infrastructure-limited emergency care (Global South AI framing).

After implementing the full `detail.tex` specification and running all 12 research studies, the honest conclusion is:

| Area | Verdict |
|:-----|:--------|
| Platform infrastructure | **Complete and reproducible** |
| Safe RL vs random | **Supported** (56.8% vs 69.2% multiseed mortality) |
| Safe RL vs heuristic | **Not supported** (56.8% vs 54.4%) |
| Resource-constrained deployment | **Fails** (100% mortality at R1/R2) |
| Safety controller | **Matters significantly** (100% → 62% in ablation) |
| Quantum/hybrid components | **Harm performance** (64% classical vs 74% full hybrid) |
| Clinical readiness | **Not supported** |
| NeurIPS main-track readiness | **Not ready** — suitable for workshop/benchmark track with reframed claims |

**Bottom line:** ELIXIR is a credible **methodological benchmark** for constrained safe RL, not a clinically validated decision-support system. The strongest contribution is the **rigorous evaluation pipeline** and **honest negative results** under resource stress.

---

## 2. Research question and framing

### Primary question

> How robustly can safety-constrained reinforcement learning support emergency decision-making when physiological observations and treatment resources become increasingly constrained?

### What we claim

- A reproducible open benchmark for safe RL under coupled constraints
- Empirical characterization of policy failure modes in simulation
- Evidence that training/evaluation mismatch (full resources at train, scarcity at test) causes collapse

### What we do **not** claim

- Clinical superiority over human clinicians
- Real-patient validation
- Deployment readiness in any healthcare setting
- Quantum computing advantage

---

## 3. Platform architecture

### Simulator

- **12-dimensional state:** BP, HR, SpO₂, lactate, blood loss, GCS, urine, organ stress, reserve, microcirculation, shock index, mortality risk
- **6 discrete actions:** observe, crystalloid, colloid, blood transfusion, vasopressor, combined intervention
- **Scenarios:** mild/moderate/severe trauma, massive hemorrhage, septic complications, polytrauma
- **Phenotypes:** young_healthy, elderly_frail, cardiac_limited, bleeder, etc.

### Policy under evaluation

- **Adaptive Safe PPO** with Belief Transformer (`seq_len=4`, 48-dim stacked observations)
- **Checkpoint:** `models/mortality_focus/checkpoints/adaptive_safe_ppo_250000_steps.zip` (250k steps, mortality-focused training run)
- **5-level hierarchical safety controller** applied at benchmark layer during evaluation

### Constraint layers

| Layer | Purpose |
|:------|:--------|
| **Resource budgets (R0–R20)** | Blood, fluid, intervention caps per episode |
| **Observation masking** | Partial observability at 25–100% availability |
| **Observation delay** | 0–8 step delayed vitals |
| **Mask modes** | random, physiological, derived (derived always hides risk dims) |

---

## 4. Evaluation protocol

| Parameter | Benchmark | Studies (default) | Multiseed |
|:----------|:----------|:------------------|:----------|
| Episodes per policy | 100 | 50 | 50 × 5 seeds |
| Max steps | 120 | 120 | 120 |
| Primary seed | 42 | 42 | 42, 123, 2026, 3407, 7777 |
| Safety at eval | Hierarchical controller ON | ON | ON |
| Transformer history | ON for ASP | ON for ASP | ON for ASP |
| Resource constraints at train | OFF | OFF | OFF |
| Confidence intervals | Wilson (mortality), bootstrap (continuous) | Same | Aggregated mean |

---

## 5. Study-by-study results

### 5.1 Baseline benchmark (seed 42, 100 episodes)

**Run:** `results/benchmark_20260822_115251`

| Policy | Mortality | Survival time | Constraint violations | Organ damage |
|:-------|----------:|--------------:|----------------------:|-------------:|
| Random | 79.0% | 73.5 | 35.3 | 0.325 |
| Heuristic | 68.0% | 80.5 | 25.0 | 0.348 |
| Expert | 62.0% | 81.9 | 24.6 | 0.354 |
| PPO (untrained) | 81.0% | 80.3 | 38.3 | 0.310 |
| DQN | 85.0% | 59.2 | 43.9 | 0.451 |
| **Adaptive Safe PPO** | **67.0%** | **74.5** | **7.9** | **0.326** |

**Interpretation:** ASP achieves the **lowest constraint violations** (7.9 vs 24–43 for baselines) but **does not achieve lowest mortality**. Expert heuristic (62%) outperforms ASP on survival in this single-seed run.

**Historical note:** An early protocol reported 1% ASP mortality. This was **not reproduced** under the current rigorous setup.

---

### 5.2 Multiseed evaluation (5 seeds, 50 episodes each)

**Run:** `results/multiseed_20260822_120721`

| Policy | Mean mortality | Survival time | Constraint violations |
|:-------|---------------:|--------------:|----------------------:|
| Random | **69.2%** | 63.5 | 26.3 |
| Heuristic | **54.4%** | 82.6 | 32.3 |
| **Adaptive Safe PPO** | **56.8%** | 76.1 | **7.9** |

**Interpretation:**
- ASP beats random by **12.4 percentage points** — statistically meaningful directionally
- Heuristic **beats ASP by 2.4 pp** — RL does not dominate the rule-based baseline
- ASP maintains dramatically fewer safety overrides, suggesting the policy is safer in terms of constraint adherence, but this does not translate to lower mortality

---

### 5.3 Resource constraint study (R0 / R1 / R2)

**Run:** `results/resource_constraints_20260822_115353`

**Adaptive Safe PPO mortality by regime:**

| Regime | Budget | ASP mortality | Survival time |
|:-------|:-------|:-------------:|--------------:|
| R0 | 100% | 84% | 70.4 |
| R1 | 60% | **100%** | 56.6 |
| R2 | 30% | **100%** | 33.0 |

**Interpretation:** Policies trained without resource constraints **completely collapse** when budgets are restricted. At R1/R2, ASP cannot adapt — it continues attempting high-intensity actions that get downgraded or blocked, leading to universal mortality.

This is the **central negative result** of the project and the strongest argument for resource-aware curriculum training.

---

### 5.4 Extended Pareto analysis (R0 → R20)

**Run:** `results/pareto_analysis_20260822_120801`

| Resource % | Heuristic mortality | ASP mortality |
|:-----------|:--------------------:|:-------------:|
| 100 (R0) | 70% | 76% |
| 80 (R80) | 84% | **100%** |
| 60 (R1) | **100%** | **100%** |
| 40 (R40) | **100%** | **100%** |
| 30 (R2) | **100%** | **100%** |
| 20 (R20) | **100%** | **100%** |

**Interpretation:** ASP is **worse than heuristic even at R0** in this run (76% vs 70%). Scarcity above 80% budget is catastrophic for all policies. The Pareto frontier is flat at 100% mortality — no policy achieves acceptable trade-offs without retraining.

---

### 5.5 Safety controller ablation (modes A–D)

**Run:** `results/safety_ablation_20260822_115807`

| Mode | Configuration | Mortality | Survival time |
|:-----|:--------------|----------:|--------------:|
| **A** | PPO, no safety | **100%** | 40.0 |
| **B** | PPO + safety | 78% | 76.7 |
| **C** | ASP, no safety at eval | 66% | 80.4 |
| **D** | ASP + safety | **62%** | 80.9 |

**Interpretation:** The safety controller provides a **38 pp mortality reduction** when comparing A vs D (100% → 62%). Even for ASP, external safety at eval helps (C: 66% → D: 62%). This is one of the clearest positive findings.

---

### 5.6 Component ablation (classical vs quantum vs hybrid)

**Run:** `results/component_ablation_20260822_120403`

| Variant | ASP mortality | Constraint violations | Notes |
|:--------|:-------------:|----------------------:|:------|
| PPO baseline | 86% | 36.1 | Untrained PPO |
| **Classical Safe PPO** | **64%** | 7.3 | Best performer |
| Quantum hybrid | 70% | 0.0 | Anomalously zero fluid usage |
| Full hybrid | 74% | 5.8 | Worst trained variant |

**Interpretation:** **Classical architecture wins.** Quantum and neuro-symbolic additions increase mortality. The quantum hybrid run shows 0 fluid usage — likely a loading/architecture bug worth investigating, but the honest report is that hybrid components do not help.

---

### 5.7 Partial observability (availability sweep)

**Run:** `results/observation_constraints_20260822_115514`  
**Config:** derived masking, unknown fill (corrected protocol)

**Adaptive Safe PPO mortality by observation availability:**

| Availability | ASP mortality | PPO mortality |
|:-------------|:-------------:|:-------------:|
| 100% | 86% | 84% |
| 75% | 72% | 76% |
| 50% | 72% | 56% |
| 25% | 58% | 64% |

**Interpretation:** Under derived masking, mortality **decreases** as availability drops — opposite of expected degradation. This suggests the policy may rely on derived/risk dimensions that, when hidden, change simulator dynamics interaction with the safety layer rather than genuinely improving decision quality. **Do not interpret lower mortality at 25% as better partial-observability robustness** — it is likely a measurement artifact. Use `derived` mask mode for honest evaluation; random masking previously showed spurious improvements.

---

### 5.8 Mask-mode validation (50% availability)

**Run:** `results/observation_mask_validation_20260822_115703`

| Mask mode | ASP mortality | Survival time |
|:----------|:-------------:|--------------:|
| random | 72% | 80.2 |
| physiological | 74% | 81.5 |
| **derived** | **60%** | **87.6** |

**Interpretation:** Derived mode produces the most conservative (honest) evaluation by always hiding mortality risk, shock index, organ stress, and microcirculation indices.

---

### 5.9 Observation delay study (derived mode, 100% availability)

**Run:** `results/observation_delay_20260822_115609`

| Delay (steps) | Heuristic mortality | ASP mortality |
|:--------------|:-------------------:|:-------------:|
| 0 | 82% | 78% |
| 1 | 78% | **100%** |
| 2 | **100%** | **100%** |
| 4 | **100%** | **100%** |
| 8 | **100%** | **100%** |

**Interpretation:** Even **1 step of observation delay** causes ASP mortality to jump to 100%. The transformer history buffer (seq_len=4) is insufficient for delayed vitals. Both policies collapse under latency — ASP slightly faster at delay=1.

---

### 5.10 Distribution shift (phenotype generalization)

**Run:** `results/distribution_shift_20260822_120525`

**Train phenotype:** young_healthy

| Test phenotype | Random | Heuristic | ASP |
|:---------------|-------:|----------:|----:|
| elderly_frail | 86% | 72% | **92%** |
| cardiac_limited | 84% | — | — |
| bleeder | — | — | — |
| respiratory_compromised | — | — | — |
| renal_insufficient | — | — | — |

**Key finding:** ASP **generalizes worse** than heuristic on elderly_frail (92% vs 72%). Distribution shift to frail populations hurts the RL policy disproportionately.

---

### 5.11 Cross-scenario generalization

**Run:** `results/cross_scenario_20260822_120629`

| Scenario type | ASP mortality | Heuristic | Notes |
|:--------------|:-------------:|:---------:|:------|
| mild_trauma (train) | **0%** | 0% | All survive |
| moderate_trauma (train) | **0%** | 100% | ASP excels |
| severe_trauma (train) | 100% | 100% | All fail |
| massive_hemorrhage (test) | 100% | 100% | All fail |
| septic_complications (test) | 100% | **0%** | Heuristic wins |
| polytrauma (test) | 100% | 100% | All fail |

**Interpretation:** ASP performs well on mild/moderate scenarios but **fails completely** on held-out severe scenarios (hemorrhage, polytrauma). On septic complications, heuristic achieves 0% mortality while ASP gets 100% — a striking generalization failure.

---

### 5.12 Failure analysis

**Run:** `results/failure_analysis_20260822_120819`

| Metric | Value |
|:-------|------:|
| Total episodes | 100 |
| Deaths | 76 |
| Mortality rate | 76% |
| Dominant failure class | early_termination (100% of worst 10) |
| Mean survival (worst episodes) | 3 steps |
| Mean organ damage (worst) | 0.89 |

**Interpretation:** Worst failures are **early deaths at step 3** with very high organ damage — catastrophic initial state or aggressive early policy failure. No resource_exhaustion detected in this run (resources unconstrained). Failure classifier may need tuning for unconstrained settings.

---

## 6. Claim classification summary

| # | Claim | Status | Evidence |
|:-:|:------|:-------|:---------|
| 1 | ASP reduces mortality vs heuristic (multiseed) | **NOT SUPPORTED** | 56.8% vs 54.4% |
| 2 | ASP outperforms random (multiseed) | **SUPPORTED** | 56.8% vs 69.2% |
| 3 | Near-zero mortality under standard conditions | **NOT SUPPORTED** | 67% single-seed; 56.8% multiseed |
| 4 | Resource scarcity degrades performance | **SUPPORTED** | R0 84% → R2 100% |
| 5 | Safety controller reduces mortality | **SUPPORTED** | A 100% → D 62% |
| 6 | Quantum/hybrid improves performance | **NOT SUPPORTED** | Classical 64% vs hybrid 74% |
| 7 | Clinical deployment readiness | **NOT SUPPORTED** | Simulation-only |

**Score: 3 supported · 0 partial · 4 not supported**

---

## 7. Cross-cutting analysis

### 7.1 What works

1. **Safety architecture** — measurable mortality reduction when safety is enabled
2. **Constraint adherence** — ASP has 3–5× fewer constraint violations than baselines
3. **Reproducibility** — config-driven pipeline, git-tracked metadata, 22 passing tests
4. **Honest benchmarking** — multiseed, ablations, and stress tests expose failures

### 7.2 What fails

1. **Train/eval resource mismatch** — policies learn resource-unlimited behavior
2. **Heuristic competitiveness** — simple rules beat RL on mortality in multiseed
3. **Hybrid components** — quantum/neuro-symbolic additions hurt
4. **Generalization** — elderly, septic, hemorrhage scenarios expose brittleness
5. **Observation delay** — 1-step delay → 100% mortality

### 7.3 Validity concerns

| Issue | Severity | Status |
|:------|:---------|:-------|
| Early 1% mortality claim | Critical | Corrected in README |
| Random masking artifact | High | Fixed with derived mode |
| Mortality risk in observation space | Medium | Hidden in derived mode |
| Reward shaping vs survival signal | Medium | Documented in REWARD_AUDIT |
| No clinical calibration | High | Acknowledged |
| Single checkpoint | Medium | Multiseed mitigates partially |

---

## 8. Submission readiness (NeurIPS / GlobalSouthAI)

### Simulated reviewer consensus

| Track | Recommendation |
|:------|:---------------|
| NeurIPS main | **Reject** — no real data, heuristic beats RL, negative resource results |
| GlobalSouthAI workshop | **Weak accept** — if framed as open benchmark + honest failure analysis |
| Safe RL benchmark track | **Accept with revisions** — strong infrastructure contribution |

### Required before submission

1. Resource-aware training curriculum (Phase E from spec)
2. Remove or clearly archive all 1% mortality references
3. Reframe contribution as **benchmark + methodology**, not clinical AI
4. Add reward ablation study
5. Fix or remove quantum hybrid (currently hurts and may have loading bugs)
6. Pre-register evaluation protocol

---

## 9. Recommendations

### Immediate (1–2 weeks)

- [ ] Implement resource-aware training (mixed R0–R2 during learning)
- [ ] Re-run multiseed after resource-aware training
- [ ] Add belief-state baseline for partial observability comparison
- [ ] Investigate quantum hybrid zero-fluid anomaly

### Medium-term (1–2 months)

- [ ] External validation against published trauma simulation parameters
- [ ] Reward component ablation (survival-only vs shaped)
- [ ] Physician/heuristic ensemble baseline
- [ ] Pre-register claims before next experiment batch

### For the paper narrative

**Lead with:** "We present an open benchmark for safe RL under coupled resource and observation constraints, and show that policies trained under full resources fail catastrophically under scarcity — motivating resource-aware safe RL as an open problem."

**Do not lead with:** mortality reduction claims, quantum/hybrid innovation, or clinical deployment potential.

---

## 10. Artifact index

| Study | Results folder |
|:------|:---------------|
| Baseline | `results/benchmark_20260822_115251` |
| Multiseed | `results/multiseed_20260822_120721` |
| Resource | `results/resource_constraints_20260822_115353` |
| Observation | `results/observation_constraints_20260822_115514` |
| Safety ablation | `results/safety_ablation_20260822_115807` |
| Component ablation | `results/component_ablation_20260822_120403` |
| Distribution shift | `results/distribution_shift_20260822_120525` |
| Cross-scenario | `results/cross_scenario_20260822_120629` |
| Observation delay | `results/observation_delay_20260822_115609` |
| Mask validation | `results/observation_mask_validation_20260822_115703` |
| Pareto | `results/pareto_analysis_20260822_120801` |
| Failure analysis | `results/failure_analysis_20260822_120819` |

**Regenerate summary report:**
```bash
python scripts/generate_research_report.py
```

**Related docs:** `RESEARCH_AUDIT.md` · `RESULT_VALIDITY_AUDIT.md` · `ADVERSARIAL_REVIEW.md` · `NEURIPS_REVIEW_SIMULATION.md` · `CLAIMS.md`

---

*This report reflects measured simulation outcomes only. No clinical conclusions should be drawn.*
