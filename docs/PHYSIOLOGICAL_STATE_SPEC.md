# Physiological State Specification

Variables from `TraumaDigitalTwin.get_state()` — **no invented dimensions**.

| Index | Name | Unit (sim) | Range (obs space) | Derived | In reward | Agent-visible |
|------:|:-----|:-----------|:------------------|:--------|:----------|:----------------|
| 0 | bp | mmHg (sim) | [0, 200] | no | yes (MAP proxy) | yes |
| 1 | hr | bpm | [0, 220] | no | yes | yes |
| 2 | spo2 | % | [0, 100] | no | yes | yes |
| 3 | lactate | mmol/L | [0, 20] | no | yes | yes |
| 4 | blood_loss | L | [0, 50] | no | indirect | yes |
| 5 | gcs | score | [3, 15] | no | yes | yes |
| 6 | urine_output | mL/h | [0, 500] | no | yes | yes |
| 7 | organ_stress | [0,1] | [0, 1] | no | yes | yes (maskable) |
| 8 | reserve | [0,1] | [0, 1] | no | yes | yes |
| 9 | microcirculation | [0,1] | [0, 1] | no | yes | yes (maskable) |
| 10 | shock_index | hr/max(bp,1) | [0, 5] | **yes** | yes | yes |
| 11 | mortality_risk | [0,1] | [0, 1] | **yes** | yes | yes (maskable) |

## Transition behavior

- Updated each simulator step via `simulator/engine.py` physiology dynamics.
- Termination: bp < 45, spo2 < 65, mortality_risk > 0.9, or step > 120.

## Partial observability

When `observation_constraints.enabled` and `availability < 1.0`, derived dims `[7, 9, 10, 11]` may be masked (`config/protocols/main_track.yaml`).

## PINN bounds

Aligned with env observation space in `pinn/constraints.py` (`PhysiologicalBounds`).

## Controllability

6 discrete actions (fluids, blood, vasopressors, etc.) — see `env/trauma_env.py` action space.

## Observability for PINN reconstruction

`PINNStateReconstructor` maintains a short history (default seq_len=4) of masked clinical observations + actions.
