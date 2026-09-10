# ELIXIR-PINN Review Simulation

Adversarial review simulation (Phase 42). Update after PINN experiments complete.

## Reviewer 1 — Reinforcement learning

**Questions:**
- Is RC-Safe-PPO retrained or only wrapped at eval? → **Eval-only wrappers**; same checkpoint as canonical baseline.
- Are PINN variants fairly matched in compute? → B uses same transition budget as PINN training data.
- Multiple comparisons corrected? → Report individual metrics; avoid p-hacking across 5 variants.

**Likely concern:** Full-obs conditions may show no mortality gain if PINN only affects shields.

## Reviewer 2 — Physics-informed ML

**Questions:**
- Where are the PDEs? → **Constraint-based residuals only**; documented in `PINN_PHYSICS_FORMULATION.md`.
- Is f_DT + Δf identifiable? → Residual trained against simulator ground truth; consistency loss included.
- Calibration of MC dropout? → Explicitly not assumed; U_cal reported.

**Likely concern:** Residual target uses s'−s proxy in fast training loop — verify against full f_DT in validation.

## Reviewer 3 — Healthcare AI

**Questions:**
- Clinical claims? → **None.** Simulation-only throughout.
- State variables real? → Mapped from `TraumaDigitalTwin.get_state()` audit.
- Safety shield interpretable? → Action filtering via physiological bounds + mortality risk.

## Reviewer 4 — Robust ML

**Questions:**
- Partial obs + resource factorial? → `pinn_robustness.yaml` conditions.
- Distribution shift? → `pinn_distribution_shift.yaml` (severity flag).
- Seed count? → 5 seeds primary; matches main track protocol.

## Reviewer 5 — Global South / responsible AI

**Questions:**
- Resource scarcity tested? → R1 regimes in robustness config.
- Observation masking reflects low monitoring? → Derived dim masking @ 50%.
- Compute cost for low-resource settings? → H10 / train_metadata runtime reported.

## Meta-review recommendation (pre-experiment)

Accept as **technical report / workshop** unless PINN shows measurable robustness under partial obs **without** hiding RC-Safe-PPO nominal regression vs heuristic.

## Action items before submission

- [ ] Run full pipeline with 5 seeds
- [ ] Populate claim audit from JSON
- [ ] Add PINN figure: robustness degradation curves
- [ ] Keep canonical 41.6% result visible alongside PINN variants
