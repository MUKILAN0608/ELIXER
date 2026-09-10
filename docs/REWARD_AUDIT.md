# Reward Function Audit (Phase C)

> Internal audit of `rl/reward.py` for research validity. Not a clinical guideline.

## Reward components

The trauma RL reward combines:

1. **Survival signal** — bonus for living, penalty on death (`death_penalty`, `survival_bonus`)
2. **Physiological shaping** — MAP, lactate, shock index proximity to targets
3. **Action cost** — discourages excessive blood/fluid use
4. **Safety integration** — optional penalty when hierarchical safety overrides actions

## Known issues

| Issue | Severity | Impact |
|:------|:---------|:-------|
| Dense shaping may dominate sparse death signal | Medium | Policy can optimize proxy metrics without reducing mortality |
| Blood/fluid costs not tied to resource budgets during training | High | Policies learn resource-agnostic behavior; fail at R1/R2 |
| Mortality risk in observation (dim 11) used in reward indirectly | Low | Potential information leakage if not masked consistently |
| No explicit constraint-violation penalty in base reward | Medium | Safety layer handles violations at inference only |

## Recommendations

1. **Train with resource constraints enabled** so action costs reflect scarcity.
2. **Increase death_penalty** relative to shaping terms for clearer survival objective.
3. **Log reward decomposition** per episode for failure analysis.
4. **Ablate shaping terms** (MAP-only, lactate-only) to test which drive policy behavior.

## Verdict

The reward is **adequate for exploratory simulation** but **not calibrated for publication claims** about mortality reduction without ablation studies isolating shaping vs survival terms.

**Status:** PARTIALLY VALID — requires resource-aware training and reward ablation before strong claims.
