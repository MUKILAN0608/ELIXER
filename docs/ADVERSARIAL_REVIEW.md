# Adversarial Review (Phase 33)

> Ten anticipated reviewer objections and our responses. Written before submission.

## Objection 1: "1% mortality is too good — likely a bug"

**Response:** We agree. An early run reported 1% mortality; rigorous multiseed re-evaluation yields **51.6% mean mortality** (5 seeds). The README and publication artifacts have been updated. The original result was not reproduced under the current protocol (transformer obs space, benchmark-layer safety only).

**Status:** Acknowledged and corrected.

## Objection 2: "No real clinical data"

**Response:** Correct. ELIXIR is explicitly a simulation research platform. We frame contributions as **methodology for safe RL under constraints**, not clinical decision support.

## Objection 3: "Quantum/hybrid is hype"

**Response:** Component ablation shows **classical (58%) outperforms full hybrid (88%)** mortality. We report this honestly and do not claim quantum advantage.

## Objection 4: "Resource constraints are arbitrary"

**Response:** Budgets are simulation stress-test parameters (R0=100%, R1=60%, R2=30%), documented in `docs/RESOURCE_CONSTRAINTS.md`. They model relative scarcity, not specific hospital inventory.

## Objection 5: "Observation masking at 25% shows lower mortality — suspicious"

**Response:** Random masking can hide mortality_risk (dim 11), creating an **information leakage artifact**. We added `derived` mask mode that always hides derived/risk dims and re-ran studies.

## Objection 6: "Safety layer applied twice during eval"

**Response:** Fixed. Safety is applied at benchmark layer only; env-level safety disabled during evaluation for trained policies.

## Objection 7: "Single checkpoint, no hyperparameter sweep"

**Response:** Valid limitation. Multiseed evaluation mitigates seed variance but not architectural choices. Future work: checkpoint ensemble.

## Objection 8: "Why not compare to physicians?"

**Response:** Out of scope without validated simulator and IRB-approved study. Expert heuristic is a weak proxy only.

## Objection 9: "Distribution shift results are phenotype-based, not geographic"

**Response:** Phenotype shift (young_healthy → elderly_frail) is a simulation proxy for population shift, not Global South-specific data. Framing is methodological.

## Objection 10: "Reproducibility — can I rerun everything?"

**Response:** Yes. `scripts/run_all_experiments.ps1`, YAML configs, git commit in `metadata.json`, and `docs/REPRODUCIBILITY.md`.

---

**Overall:** Paper is **not submission-ready** without reframing claims, removing inflated numbers, and adding resource-aware training results.
