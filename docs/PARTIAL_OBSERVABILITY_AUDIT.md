# Partial Observability Audit

> Required before interpreting observation-degradation results (detail.tex §9).

## Suspicious historical result (DEPRECATED)

Earlier single-seed runs reported *lower* mortality with *less* observation:

| Availability | Mortality |
|:-------------|----------:|
| 100% | 70% |
| 75% | 60% |
| 50% | 58% |
| 25% | 40% |

**This pattern is NOT used for primary claims.** It likely reflects evaluation variance,
checkpoint selection, or confounding — not a genuine information benefit.

## Implementation audit

### Masking location
- `env/constraints.py` — `ObservationMaskManager`
- Applied in `env/trauma_env.py` **after** state transition, **before** agent observation

### Verified properties

| Check | Status |
|:------|:-------|
| Reward unchanged by masking | ✅ `compute_reward()` uses ground-truth state |
| Termination unchanged | ✅ Death logic uses simulator state, not observation |
| Simulator dynamics unchanged | ✅ Masking is observation-only |
| Mortality computed from simulator | ✅ Not from masked obs |
| Reproducible with seed | ✅ `ObservationMaskManager` seeded |
| Identical masking across models | ✅ Same `observation_constraints` in eval config |

### Masking modes

| Mode | Dims masked | Purpose |
|:-----|:------------|:--------|
| `random` | Random subset | Sanity check |
| `physiological` | BP, HR, SpO2, lactate, GCS, urine | Clinical sensor loss |
| `derived` | organ_stress, micro, shock, mortality_risk | Derived-risk feature loss (primary protocol) |

### Remaining concern

Dim 11 (`mortality_risk`) appears in observation space. When unmasked, policies may
exploit this derived signal. Primary protocol uses **derived masking** at 50%/25%
availability to mitigate leakage.

## Canonical partial-obs results (multiseed)

From `neurips_main_track` canonical benchmark:

| Condition | Heuristic | RC-Safe-PPO |
|:----------|----------:|------------:|
| R0 full (100%) | 58.0% | **41.6%** |
| R0 partial (50%) | **77.6%** | 84.8% |
| R0 severe partial (25%) | **80.0%** | 86.0% |

**Conclusion:** Under rigorous multiseed protocol, partial observability **degrades**
RL relative to heuristics. H6 (belief modeling helps masking) = **NOT SUPPORTED**.

## Hardening verification (2026-08-22)

| Check | Verified |
|:------|:--------:|
| Masking affects observations only | ✅ |
| Reward uses ground-truth state | ✅ |
| Simulator state unchanged by mask | ✅ |
| Mortality from simulator termination | ✅ |
| No future information in delayed obs | ✅ |
| Mask reproducible per seed | ✅ |
| 100% availability disables masking | ✅ (fixed in `env_factory.py`) |

### Extended sweeps

| Sweep | Status |
|:------|:-------|
| 100 / 75 / 50 / 25% availability | ✅ `observation` study |
| 10% availability | ⚠️ Not run (extreme; optional) |
| Delay 0/1/2/4/8 steps | ✅ `observation_delay` study |
| Belief vs RC-Safe-PPO under masking | H6 NOT SUPPORTED |

Regenerate factorial: `python -m experiments.run_experiment --config config/experiments/resource_obs_factorial.yaml`

## Validation study

Run: `config/experiments/observation_mask_validation.yaml`  
Results: `results/observation_mask_validation_*`

Regenerate: `python publication/generate_results.py`
