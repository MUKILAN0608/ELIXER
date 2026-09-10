# ELIXIR-P2B Results

> Graph-structured, continuous-time physiological representation constrained by
> physical, physiological, and biological knowledge for Safe RL. Simulation-only.

_Generated 2026-08-26T09:55:57.052236_

## Dynamics prediction & scientific consistency (held-out test)

| Variant | 1-step RMSE | PCE | PhCE | BCE | Params |
|:--|--:|--:|--:|--:|--:|
| B | 3.211 | 0.042 | 0.019 | 0.019 | 14540 |
| C | 3.315 | 0.137 | 0.020 | 0.019 | 28044 |
| D | 3.290 | 0.092 | 0.018 | 0.018 | 28044 |
| E | 3.250 | 0.147 | 0.003 | 0.003 | 28044 |
| F | 3.293 | 0.088 | 0.003 | 0.003 | 28044 |
| G | 3.267 | 0.100 | 0.003 | 0.003 | 28044 |
| H | 3.159 | 0.088 | 0.004 | 0.004 | 61452 |

## Multi-step rollout RMSE

| Variant | h1 | h5 | h10 | h20 |
|:--|--:|--:|--:|--:|
| B | 2.163 | 9.738 | 19.892 | 37.600 |
| C | 2.422 | 12.418 | 26.314 | 52.891 |
| D | 2.281 | 13.226 | 28.936 | 59.836 |
| G | 2.240 | 12.282 | 26.019 | 51.607 |
| H | 2.142 | 2.948 | 3.961 | 6.446 |

## Partial-observation mortality (5-seed)

| Condition | A | C | D | G |
|:--|--:|--:|--:|--:|
| obs1.0 | 39.2% | 42.0% | 37.6% | 40.0% |
| obs0.75 | 39.6% | 40.0% | 34.0% | 42.4% |
| obs0.5 | 43.6% | 41.6% | 46.4% | 38.4% |
| obs0.25 | 44.0% | 44.4% | 44.4% | 36.0% |

## Hypothesis classification

- **H1:** NOT SUPPORTED
- **H2:** SUPPORTED
- **H3:** SUPPORTED
- **H4:** SUPPORTED
- **H5:** SUPPORTED
- **H6:** PARTIALLY SUPPORTED
- **H7:** PARTIALLY SUPPORTED
- **H8:** NOT SUPPORTED
- **H9:** SUPPORTED
- **H10:** PARTIALLY SUPPORTED

## Statistical caveats (read before citing)

- **Downstream RL used the clinical heuristic as the base policy**: no trained
  RC-Safe-PPO checkpoint was present in this environment (`models/` is empty).
  The canonical 41.6% RC-Safe-PPO result (spec §0) is preserved and NOT overwritten;
  downstream P2B-vs-trained-policy claims remain INSUFFICIENT EVIDENCE pending a checkpoint.
- **Partial-observation differences are not statistically significant** at 5 seeds
  (all paired-seed p > 0.2, see `statistics/significance.json`) and the sign flips
  across conditions — consistent with effects within seed-level noise.
- **Dynamics/consistency comparisons use a single training seed (42)** and are point
  estimates, not seed-level significance tests.
- Neural CDE (variant H) shows the clearest real effect: dramatically lower 20-step
  rollout error than ODE variants (see multi-step table).

See `docs/P2B_HYPOTHESES.md`, `docs/P2B_CLAIM_AUDIT.md`, `docs/ELIXIR_P2B_REVIEW_SIMULATION.md`.