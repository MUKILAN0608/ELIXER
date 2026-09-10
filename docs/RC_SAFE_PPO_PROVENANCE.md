# RC-Safe-PPO Checkpoint Provenance & Validation

_Generated for ELIXIR-P2B-CDE final validation (detail.tex §3–4, §31)._

## Checkpoint

| Field | Value |
|:--|:--|
| Path | `models/resource_aware_mixed/adaptive_safe_ppo.zip` |
| Size | 5.13 MB |
| sha256 | `788d10c160066dbec716bbb2e4e079eba32b54bfffa4eb8f71784b881e66259c` |
| Algorithm | AdaptiveSafePPO (SB3-based) |
| Training config | `config/train_resource_aware_mixed.yaml` |

## Training configuration (from `config/train_resource_aware_mixed.yaml`)

| Field | Value |
|:--|:--|
| seed | 42 |
| total_timesteps | 100,000 |
| max_steps | 120 |
| use_transformer | true (seq_len 4, features_dim 128) |
| curriculum | mixed_resource (R0–R2) |
| reward_mode | full |
| learning_rate | 3e-4 |
| gamma | 0.99 |
| n_steps | 2048 |
| batch_size | 64 |
| death_penalty | -100.0 |
| survival_bonus | 50.0 |

## Observation / action space

- Observation: transformer history stack (seq_len 4 × 12 clinical dims), resolved via `experiments/env_factory.make_env_factory(..., stack_transformer_history=True)`.
- Action space: 6 discrete interventions (`TraumaDigitalTwin.decode_action`).
- Safety controller: enabled during evaluation (`use_safety=True`).

## Baseline sanity evaluation (STEP 2)

Evaluated variant **A = RC-Safe-PPO** at **R0, full observation**, 50 episodes/seed, seeds 42–46:

| Seed | Mortality | Survival time | Safety interventions |
|:--|--:|--:|--:|
| 42 | 0.500 | 95.2 | 2.3 |
| 43 | 0.700 | 56.1 | 1.2 |
| 44 | 0.280 | 86.7 | 0.94 |
| 45 | 0.140 | 103.3 | 1.3 |
| 46 | 0.380 | 74.8 | 0.74 |
| **Mean ± SD** | **0.400 ± 0.191** | | |

## Discrepancy analysis

| Reference | Mortality | This eval | Verdict |
|:--|:--|:--|:--|
| Historical 5-seed measured | 0.368 ± 0.146 | 0.400 ± 0.191 | **Consistent** (within 1 SD) |
| Canonical main-track | 0.416 | 0.400 | **Consistent** (Δ = 0.016) |

The reproduced baseline (0.400) falls between the two protected historical values and
well within their variability. **Checkpoint is VALID and compatible** with the current
environment, observation/action spaces, and safety controller.

## Decision

- ✅ Checkpoint located at the expected path — no reproduction required.
- ✅ Loads and runs as `rc_safe_ppo` (not heuristic fallback).
- ✅ Baseline matches historical performance.
- → Proceed to the final trained-policy RL comparison (A / G / H), seeds 42–46.

Note: seed-level variance is high (SD 0.19) at 50 episodes/seed — downstream P2B-vs-baseline
comparisons are interpreted with paired-seed tests and reported as non-significant where
CIs overlap.
