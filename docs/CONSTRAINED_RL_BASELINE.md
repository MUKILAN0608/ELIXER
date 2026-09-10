# Constrained RL Baseline — Scope Decision

## Status: NOT INCLUDED

Constrained RL baseline (CPO or standalone Lagrangian PPO) was **not** included in this
study because a validated implementation could not be established within scope.

## Rationale

1. **Stable-Baselines3** does not ship a production CPO implementation compatible with
   our `Discrete(6)` action space and custom `SafeTraumaEnv`.

2. **Adaptive Safe PPO** already integrates hierarchical safety into the learning signal
   via risk penalties and safety-aware callbacks — this is the project's primary safe-RL
   method, not a post-hoc filter only.

3. A custom Lagrangian PPO wrapper would require:
   - Formal constraint definition over trajectory costs
   - Validated dual-variable updates with convergence guarantees
   - Matched tuning budget vs RC-Safe-PPO

   Without independent validation, including such a baseline would risk an incorrect
   comparison that appears rigorous but is not.

## What we use instead

| Comparison | Role |
|:-----------|:-----|
| **PPO (trained, fair budget)** | Standard RL without safety integration |
| **Safe PPO (Model A)** | Full-resource Adaptive Safe PPO with safety in loop |
| **RC-Safe-PPO** | Resource-aware curriculum + safety |
| **Safety ablation A–D** | Causal evidence for hierarchical safety controller |

## Future work

Implement CPO or Lagrangian PPO using a validated library (e.g. OmniSafe, Safety-Gymnasium
wrappers) on a reformulated continuous-action subspace, or discretized action CMDP with
documented constraint budgets.
