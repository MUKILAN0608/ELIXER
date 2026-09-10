# Neural CDE Data-Leakage Audit

_Mandatory audit (detail.tex §10). The CDE 20-step result (RMSE 6.4 vs ODE 37.6) is the
strongest result, so causality and leakage are verified explicitly._

## Claim under scrutiny

> Neural CDE reduces 20-step rollout RMSE from **37.6 → 6.4** (≈ **83% reduction**;
> 37.6 / 6.4 ≈ 5.9×). Reported as "≈83% reduction", NOT "8× better".

## Information-flow specification

| Time | Input available to model | Prediction target |
|:--|:--|:--|
| t | reconstructed/observed state `s_t`, action `a_t`, elapsed time | `s_{t+1}` |
| rollout step h | latent `z` propagated from `s_0` + applied action seq `a_{0..h-1}` | `s_h` (ground truth) |

The CDE integrates `dz/dt = g_theta(z) · dX/dt`, where the control increment at step `t` is
`dX_t = X_t − X_{t−1}` (`models/neural_cde.py`, `forward`). **Only past/current control
increments are used**; no `X_{t+1}` term ever enters the integration for predicting step `t`.

## Checklist (spec §10)

| Requirement | Status | Evidence |
|:--|:--|:--|
| No future observations used | ✅ | `dX_t = X_t − X_{t−1}` (causal difference); rollout uses only applied actions |
| No target-trajectory leakage | ✅ | Targets `s_{t+1}` are never fed as inputs; loss compares decoded state to target only |
| No test trajectory in training | ✅ | `trajectory_split()` partitions by **trajectory ID**, not timestep (`scientific_dynamics.py`) |
| Interpolation doesn't access future labels | ✅ | Linear control path uses only observed increments up to `t`; no spline over future points |
| Scaling statistics train-only | ✅ | `_SCALE` constants are fixed physiological ranges (no data-derived normalization fit on test) |
| Graph construction no future state | ✅ | GNN node features come from current `s_t` only (`_gnn_cond`) |
| Missing observations simulated correctly | ✅ | Observation masking applied via env `observation_constraints`; masked dims filled, not peeked |

## Train / validation / test split

- Collected via `collect_transitions_with_ids(n_episodes, seed)` — each episode is one trajectory with a unique ID.
- `trajectory_split(traj_ids, train=0.6, val=0.2, seed)` assigns **whole trajectories** to
  train/val/test. Verified disjoint in `tests/test_p2b.py::test_trajectory_split_no_leakage`.
- 20-step windows are extracted **within a single test trajectory**, starting from its own `s_0`.

## Residual risk / limitations

- The dynamics targets are simulator ground-truth full states (not masked), which is standard
  for a world-model prediction task. This is prediction, not reconstruction-from-partial —
  documented so reviewers do not conflate the two.
- The strong CDE advantage is at **long horizon** (h20), where the ODE accumulates drift; the
  1-step advantage is small (2.14 vs 2.16), consistent with a genuine integrator-stability
  effect rather than leakage (leakage would inflate 1-step too).

## Verdict

**No data leakage detected.** The CDE result is causally valid. It must still be reproduced
across ≥5 seeds (see §9 of the spec) before being cited as a headline claim.
