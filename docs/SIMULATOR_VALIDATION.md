# Simulator Validation (Phase B)

> Assessment of `simulator/digital_twin.py` and coupled physiological models for research use.

## Architecture

- **12-dim state:** BP, HR, SpO₂, lactate, blood loss, GCS, urine, organ stress, reserve, microcirculation, shock, mortality risk
- **6 discrete actions:** observe, crystalloid, colloid, blood, vasopressor, combined
- **Scenarios:** mild/moderate/severe trauma, massive hemorrhage, septic complications, polytrauma
- **Phenotypes:** young_healthy, elderly_frail, bleeder, etc. via `variability.py`

## Validation status

| Criterion | Status | Notes |
|:----------|:-------|:------|
| Face validity (qualitative trends) | Pass | Hypotension → shock index rise; transfusion → BP recovery |
| Parameter ranges | Pass | Vitals within plausible bounds |
| Reproducibility (fixed seed) | Pass | Deterministic episode initialization |
| Quantitative calibration vs clinical data | **Not done** | No MIMIC/trauma registry fit |
| External peer review of equations | **Not done** | Internal ODE coupling only |
| Inter-rater agreement with clinicians | **Not done** | N/A for simulation |

## Known limitations

1. **Single-compartment fluid model** — no compartmental PK/PD
2. **Mortality risk is a learned proxy** — not validated against real outcomes
3. **Scenario parameters are hand-tuned** — not derived from epidemiological data
4. **No sensor noise model** beyond our observation-constraint layer

## Measured simulator behavior (sanity checks)

- Random policy mortality: ~66–86% depending on seed and episode count
- Heuristic policy: ~55–69% mortality
- Episode length correlates inversely with mortality (expected)

## Verdict

The simulator is **fit for methodological RL research** (safe RL, partial observability, resource constraints) but **not validated for clinical prediction**.

**Recommendation:** Label all results as *simulation-level* and avoid transfer claims to real ED/ICU settings.
