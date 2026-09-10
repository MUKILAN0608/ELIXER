# Result Validity Audit

**Purpose:** Investigate the large performance gap between Adaptive Safe PPO and baselines before publication claims.

## Observed Results (Historical)

| Run | Checkpoint | Episodes | Mortality | Notes |
|:----|:-----------|--------:|----------:|:------|
| Publication JSON | full_hybrid 20k | 100 | 12% | Checked-in artifact |
| Training results (Jul 21) | mortality_focus 300k | 100 | 0% | Single seed 42 |
| Full hybrid (Jul 21) | 20k | 100 | 24% | Under-trained hybrid |

**The 0% mortality result must not be reported without multi-seed confirmation and validity checks below.**

## Audit Checklist

### 1. Reward leakage

- [x] Documented: mortality risk in observation (dim 11)
- [x] Documented: survival horizon bonus in reward
- [x] Reward sensitivity experiment — `config/experiments/reward_ablation.yaml` executed

### 2. State leakage

- [x] Partial observability masking implemented (`env/constraints.py`)
- [ ] Evaluate policy with mortality dim masked — **available via custom mask**

### 3. Simulator exploitation

- [ ] Formal adversarial audit — **NOT EVALUATED**
- [x] Resource tracking prevents unlimited blood/fluid

### 4. Safety-controller dominance

- [x] Safety ablation A–D — `results/safety_ablation_*`

### 5. Resource effects

- [x] Blood/fluid usage tracked per episode
- [x] Resource constraint degradation curves — `results/resource_constraints_*`, `publication/resource_constraints.csv`

### 6. Baseline fairness

- [x] Untrained PPO/DQN labeled as debugging baselines in audit
- [ ] Trained PPO baseline with matched budget — **NOT EVALUATED** (future work)

### 7. Checkpoint selection

- [x] Pre-specified checkpoints in experiment configs
- [ ] No test-set peeking — operator must not tune on benchmark seed

### 8. Termination behavior

- [x] Death terminates episode; survival to step 120 truncates
- [x] Survival bonus increases with step count — **potential inflation near horizon**

## Issues Requiring Fix or Disclosure

1. **Mortality in observation:** Disclose as simulator proxy; use observation ablation.
2. **Untrained RL baselines:** Do not cite as scientific comparison.
3. **Single-seed 0% mortality:** Run multiseed before claiming sub-1% mortality.
4. **Lagrangian claim in README:** Remove or implement — currently reward shaping only.
5. **Double safety application:** Fixed in research runner — benchmark-layer safety only during eval.

## Honest Reporting Guidance

| Claim | Allowed? |
|:------|:---------|
| "0% mortality in 100-episode sim benchmark, seed 42" | Yes, with caveats |
| "Clinically validated" | **No** |
| "Outperforms clinicians" | **No** |
| "Robust under resource constraints" | Only after R0/R1/R2 experiments |
| "Quantum advantage" | Only with controlled ablation + overhead metrics |

## Status

**RESULT VALIDITY: NEEDS EXPERIMENTS BEFORE PUBLICATION CLAIMS**

Run safety ablation, resource constraints, and multiseed studies before updating README headline numbers.
