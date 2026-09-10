# Fair RL Baselines

> Simulation-only. All baselines trained/evaluated under matched protocol where possible.

## Training manifest

| Policy | Algorithm | Steps | Checkpoint | Obs dim | Curriculum |
|:-------|:----------|------:|:-----------|--------:|:-----------|
| fair_ppo | PPO | 250,000 | `models\fair_baselines\ppo\ppo_250000_seed42.zip` | 12 | none |
| fair_dqn | DQN | 250,000 | `models\fair_baselines\dqn\dqn_250000_seed42.zip` | 12 | none |
| safe_ppo | Adaptive Safe PPO | 250,000 | `models/mortality_focus/checkpoints/adaptive_safe_ppo_250000_steps.zip` | 48 | full_resource |
| rc_safe_ppo | RC-Safe-PPO | 250,000 | `models/resource_aware_mixed/adaptive_safe_ppo.zip` | 48 | mixed_resource |

## SAC exclusion

SAC was **not** included: Stable-Baselines3 SAC requires a continuous Box action space;
TraumaEnv uses `Discrete(6)`. QR-DQN was not implemented within study scope.

## Constrained RL baseline

CPO and standalone Lagrangian PPO were **not** included. SB3 has no validated CPO;
Adaptive Safe PPO already integrates safety penalties in the learning loop (see
`docs/CONSTRAINED_RL_BASELINE.md`). A separate constrained-RL baseline could not be
validated within scope without risking an incorrect implementation.

## Evaluation (canonical R0 full obs)

| Policy | Mean mortality | ± SD | Wilson CI |
|:-------|---------------:|-----:|:----------|
| rule_based | 53.2% | 11.4% | [47.0%, 59.3%] |
| fair_ppo | 45.2% | 13.3% | [38.8%, 51.0%] |
| fair_dqn | 46.4% | 19.1% | [40.3%, 52.6%] |
| safe_ppo | 60.4% | 22.8% | [54.2%, 66.3%] |
| rc_safe_ppo | 44.4% | 8.0% | [38.4%, 50.6%] |

RC-Safe-PPO vs heuristic: p = 0.0602, Δ=+8.8 pp


## Observation-space note

- **PPO/DQN (fair):** 12-dim clinical state, no transformer stacking.
- **Safe PPO / RC-Safe-PPO:** 48-dim stacked history (seq_len=4) — same as primary paper models.

Regenerate: `python -m experiments.run_experiment --config config/experiments/fair_rl_baselines.yaml`