# NeurIPS Reviewer Simulation — Post-Hardening

> Three simulated reviews after submission hardening. Scores reflect evidence, not aspiration.

---

## Reviewer 1 — Safe RL / ML

**Score: 6/10** (was 5/10 pre-hardening)

### Strengths
- Fair trained PPO baseline with matched 250k-step budget
- RC-Safe-PPO win at R0 full obs statistically significant (p < 0.001)
- Honest negative ablation (RC-Safe-PPO++ regressed)
- Safety ablation provides causal evidence for hierarchical controller
- Resource × observation factorial quantifies interaction

### Weaknesses
- No validated CPO/Lagrangian baseline (documented skip, but gap remains)
- Safe PPO uses 48-dim stacked obs; vanilla PPO uses 12-dim — not fully matched architecture
- Partial observability failure unexplained mechanistically

### Major concerns
- RL loses to heuristic under partial obs and unconstrained multiseed
- R1/R2 collapse to 100% for all methods

### Missing experiments
- Multi-seed training (training seed 42 only)
- Belief transformer ablation under masking

### Acceptance probability: **35%** main track · **70%** workshop
**Confidence: medium**

---

## Reviewer 2 — Healthcare AI

**Score: 5/10** (was 4/10)

### Strengths
- Clear simulation-only disclaimer throughout
- No clinical deployment claims
- Resource constraints model infrastructure-limited settings plausibly

### Weaknesses
- No external clinical or second-domain validation
- Digital twin not validated against real patient trajectories
- Heuristic baseline may encode protocol knowledge RL lacks

### Major concerns
- Cannot assess clinical relevance beyond simulation
- Global South framing is methodological, not empirically grounded in regional data

### Missing experiments
- External validation on published sepsis/trauma dataset
- Clinician-in-the-loop comparison

### Acceptance probability: **15%** main track · **55%** workshop
**Confidence: high**

---

## Reviewer 3 — Robustness / Global South AI

**Score: 7/10** (was 6/10)

### Strengths
- Resource degradation curve explicitly shows collapse boundary
- Factorial design measures compounding constraints
- Failure trajectory analysis explains mechanisms
- Reproducible pipeline with canonical registry
- Claim audit prevents overclaiming

### Weaknesses
- 10% observation and extreme delay sweeps incomplete
- Distribution shift results mixed

### Major concerns
- None fatal for workshop; main track needs external domain

### Missing experiments
- Second simulator or published benchmark port

### Acceptance probability: **40%** main track · **75%** workshop
**Confidence: medium-high**

---

## Summary

| Reviewer | Pre | Post | Workshop | Main track |
|:---------|----:|-----:|:---------|:-----------|
| R1 Safe RL | 5 | **6** | ~70% | ~35% |
| R2 Healthcare | 4 | **5** | ~55% | ~15% |
| R3 Robustness | 6 | **7** | ~75% | ~40% |

**Recommendation:** Submit to **GlobalSouthAI workshop** now. Main track requires external validation.

Regenerate after new experiments: `python scripts/run_submission_hardening.py`
