# Claim Classification

> **Canonical source:** [`CLAIM_AUDIT.md`](CLAIM_AUDIT.md) (auto-generated from measured results)

Run `python publication/generate_results.py` to regenerate claims from `results/canonical_results.csv`.

## Status definitions

| Status | Meaning |
|:-------|:--------|
| **SUPPORTED** | Multiple seeds or ablations confirm under canonical protocol |
| **PARTIALLY SUPPORTED** | Directionally correct but limited scope |
| **NOT SUPPORTED** | Evidence contradicts or out of scope |
| **INSUFFICIENT DATA** | Required experiment not run |

## Primary claims (canonical — Aug 22, 2026)

| Claim | Status |
|:------|:-------|
| RC-Safe-PPO beats heuristic at R0 full obs | **SUPPORTED** (41.6% vs 58.0%) |
| RC-Safe-PPO beats heuristic everywhere | **NOT SUPPORTED** |
| Coupled curriculum (RC-Safe-PPO++) helps | **NOT SUPPORTED** (negative ablation) |
| Safety controller reduces mortality | **SUPPORTED** (100% → 62%) |
| Quantum/hybrid beats classical | **NOT SUPPORTED** |
| Clinical deployment | **NOT SUPPORTED** |

See [`HYPOTHESES.md`](HYPOTHESES.md) for H1–H9. Deprecated numbers: [`HISTORICAL_RESULTS.md`](HISTORICAL_RESULTS.md).
