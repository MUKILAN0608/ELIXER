# Historical Results (Deprecated)

> **Do not cite these for primary claims.** Superseded by canonical main-track benchmark.

## Retracted / deprecated claims

| Claim | Historical value | Status | Superseded by |
|:------|:-----------------|:-------|:--------------|
| Near-zero mortality | 0–1% (single seed) | **RETRACTED** | Multiseed: 56.8% unconstrained, 41.6% R0 |
| RC-Safe-PPO 52% at R0 | Single-seed resource eval | **SUPERSEDED** | Multiseed 41.6% (canonical) |
| neurips_primary run (43.6% / 60.4%) | Different protocol / checkpoint | **SUPERSEDED** | Main-track 41.6% / 58.0% |
| Less observation → lower mortality | 25% obs → 40% | **INVALID PATTERN** | Multiseed shows opposite |
| Quantum/hybrid superiority | Various | **NOT SUPPORTED** | Component ablation |

## Why deprecated

1. Single-seed evaluation without pre-registration
2. Checkpoint selection on test seed
3. Possible observation leakage (mortality_risk dim)
4. Inconsistent evaluation protocols across runs

## Canonical source of truth

```bash
cd c:\ELIXER\ELIXER
python publication/generate_results.py
```

Outputs:
- `results/canonical_results.csv`
- `publication/tables/table1_main_benchmark.md`
- `docs/CLAIM_AUDIT.md`
