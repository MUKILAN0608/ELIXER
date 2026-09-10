# NeurIPS Primary Benchmark Summary

> **SUPERSEDED** — use canonical benchmark: `results/neurips_main_track_*/NEURIPS_MAIN_TRACK.md`  
> Numbers below are from an earlier run with slightly different eval conditions.

> Global South setting: resource regimes + derived partial observability.

## Aggregated mortality (multiseed mean)

| Condition | Heuristic | Model A | RC-Safe-PPO |
|:----------|----------:|--------:|------------:|
| R0_full | 60.4% | 67.6% | 43.6% |
| R1_full | 100.0% | 100.0% | 100.0% |
| R0_partial | 67.2% | 80.0% | 82.4% |
| R1_partial | 100.0% | 100.0% | 100.0% |

## Statistical tests (RC-Safe-PPO vs heuristic)

- **R0_full**: p=0.0002 (significant=yes)
- **R1_full**: p=1.0000 (significant=no)
- **R0_partial**: p=0.0001 (significant=yes)
- **R1_partial**: p=1.0000 (significant=no)