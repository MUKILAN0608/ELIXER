# Model Definitions

> Canonical names for paper and benchmark. Never ambiguous.

## Model A — Full-Resource Adaptive Safe PPO

| Property | Value |
|:---------|:------|
| **Publication name** | Model A (full-resource baseline) |
| **Architecture** | PPO + hierarchical safety + optional Belief Transformer |
| **Checkpoint** | `models/mortality_focus/checkpoints/adaptive_safe_ppo_250000_steps.zip` |
| **Training** | 250k steps, full resources only, seed 42 |
| **Reward** | `full` mode (`rl/reward.py`) |
| **Safety** | Hierarchical 5-level controller (train + eval) |
| **Resource mechanism** | None during training |
| **Observation** | Full 12-dim state (or stacked history if transformer) |
| **Training budget** | 250,000 timesteps |

## RC-Safe-PPO — Resource-Constrained Safe PPO (Model B)

| Property | Value |
|:---------|:------|
| **Publication name** | RC-Safe-PPO |
| **Architecture** | Adaptive Safe PPO + Belief Transformer (seq_len=4) |
| **Checkpoint** | `models/resource_aware_mixed/adaptive_safe_ppo.zip` |
| **Training** | 100k steps, **mixed resource curriculum** (R0–R2) |
| **Config** | `config/train_resource_aware_mixed.yaml` |
| **Resource mechanism** | Per-episode regime sampling; resource-efficiency reward shaping |
| **Observation** | Full during training |
| **Primary result** | **41.6%** mortality at R0 full obs (5-seed mean) |

## RC-Safe-PPO++ — Coupled Curriculum (Negative Ablation)

| Property | Value |
|:---------|:------|
| **Publication name** | RC-Safe-PPO++ |
| **Architecture** | Same as RC-Safe-PPO |
| **Checkpoint** | `models/main_track/adaptive_safe_ppo.zip` |
| **Training** | 250k steps, **coupled resource + observation curriculum** |
| **Config** | `config/train_main_track.yaml` |
| **Resource mechanism** | Joint sampling of regime (R0–R2) and obs availability (100/75/50/25%) |
| **Result** | **82.8%** at R0 full obs — **regressed** vs RC-Safe-PPO |

## Baselines

| Name | Implementation | Training |
|:-----|:---------------|:---------|
| **Heuristic** | `rule_based` policy | None |
| **Belief heuristic** | Filter + rules | None |
| **Random** | Uniform random actions | None |
| **Expert** | Rule expert | None |
| **PPO/DQN/SAC** | SB3 defaults | **Untrained** — debugging only, not primary comparison |

## Evaluation protocol

All models above evaluated identically under:
- `config/protocols/main_track.yaml`
- `scripts/run_main_track_benchmark.py`

See [`RESULT_PROVENANCE.md`](RESULT_PROVENANCE.md) for checkpoint hashes and discrepancy resolution.
