# ELIXIR Research Audit

**Date:** 2026-07-22  
**Purpose:** Pre-modification audit of the ELIXIR repository for NeurIPS GlobalSouthAI submission readiness.

## Executive Summary

ELIXIR is a **simulation-based** safe RL platform for trauma resuscitation. The core pipeline (digital twin → Gymnasium env → Adaptive Safe PPO → hierarchical safety → benchmark) is implemented and tested. Several README claims oversell integration depth; headline mortality results require validity scrutiny before publication claims.

## Execution Pipeline (Verified)

```text
Patient state (12-dim)
    ↓
TraumaDigitalTwin.step(action)
    ↓
compute_reward(state, action, step)
    ↓
[Optional] ResourceBudgetManager.apply(action)
    ↓
[Optional] HierarchicalSafetyController.enforce_safety
    ↓
[Optional] ObservationMaskManager.process(state)
    ↓
Policy observation + reward + info
```

## Findings by Category

### Reward leakage — **MODERATE RISK**

| Issue | Location | Severity |
|:------|:---------|:---------|
| Mortality risk (dim 11) in observation | `env/trauma_env.py` | Policy receives simulator-computed mortality proxy — not clinically observable in real time |
| Survival bonus scales with `step/max_steps` | `rl/reward.py:156-157` | Incentivizes horizon survival independent of physiology |
| Tiered survival bonus when mortality < 0.3 / 0.15 | `rl/reward.py:151-154` | Uses mortality risk in reward shaping |
| Adaptive Safe PPO death/survival terminal bonuses | `SafeTraumaEnv` | Stronger than baseline reward during training |

**Mitigation implemented:** `docs/RESULT_VALIDITY_AUDIT.md`, observation masking experiments, reward sensitivity guidance.

### State leakage — **MODERATE RISK**

- Full 12-dim state includes organ stress, reserve, microcirculation, and mortality risk — partially latent in real trauma bays.
- Belief Transformer stacks history — appropriate for partial observability research but increases information if full state is used.

### Safety-controller dominance — **HIGH RISK**

- Benchmark applies hierarchical safety **externally** to all policies during evaluation.
- Trained Adaptive Safe PPO also learned under safety-integrated rewards.
- **Mandatory experiment:** safety ablation (modes A–D) in `config/experiments/safety_ablation.yaml`.

### Baseline fairness — **MODERATE RISK**

| Baseline | Issue |
|:---------|:------|
| PPO / DQN / SAC | Untrained SB3 models in benchmark — not fair comparison |
| Heuristic / Expert | No learning budget — by design, but must be labeled rule-based |
| Adaptive Safe PPO | 300k training vs 0 for RL baselines |

**Mitigation:** Report trained baselines separately; do not claim superiority over untrained PPO/DQN.

### Checkpoint selection — **MODERATE RISK**

- README cites 250k as best via early stopping; later runs show variance (0–12% mortality).
- **Rule:** Define checkpoint before evaluation; report multi-seed statistics.

### Resource-unlimited behavior — **ADDRESSED**

- Resource constraint system added: `env/constraints.py`
- Regimes R0/R1/R2 configurable via YAML
- Environment never silently exceeds budget

### Metric redundancy

- `survival_time` == `episode_length` in current benchmark (documented in README)
- `mean_mortality` used as organ damage proxy — simulation-specific

### Statistical weaknesses — **PARTIALLY ADDRESSED**

- Single-seed results in main README
- Multi-seed runner: `config/experiments/multiseed.yaml`
- Bootstrap CI and Fisher/Welch tests in `experiments/benchmark.py`

## Modules: Implemented vs Unwired

| Module | Status |
|:-------|:-------|
| Adaptive Safe PPO + Belief Transformer | **Production path** |
| Quantum / neuro-symbolic hybrid | **Implemented**, lightly trained |
| Lagrangian PPO | **Not implemented** (field exists, unused) |
| World model, curriculum, counterfactual | **Code only**, not in main trainer |
| Offline / hybrid learning modes | **Config only** |
| Distributional / Bayesian agent | **Separate path** (`rl/agent.py`) |

## Recommended Research Priority

1. Resource constraint experiments (R0/R1/R2)
2. Partial observability experiments
3. Safety ablation (A–D)
4. Multi-seed evaluation
5. Distribution shift across phenotypes
6. Component ablation (classical vs hybrid)
7. Quantum as variant — not primary story

## Global South Positioning

Valid framing: simulation-based methodological research on safe AI under resource and information constraints relevant to infrastructure-limited emergency care.

Invalid framing: deployment claims, clinical validation, superiority over human clinicians.
