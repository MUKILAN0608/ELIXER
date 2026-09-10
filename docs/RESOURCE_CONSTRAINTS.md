# Resource Constraints

ELIXIR supports configurable per-episode treatment budgets for research under resource scarcity.

## Motivation

Emergency decision-support systems in infrastructure-limited settings may face restricted blood products, IV fluids, and intervention capacity. ELIXIR models this without modifying core physiology — budgets are enforced at the environment action layer.

> **Note:** Budget values are **simulation stress-test levels**, not validated clinical thresholds.

## Configuration

```yaml
resource_constraints:
  enabled: true
  blood_budget:
    mode: percentage   # or absolute
    value: 60          # 60% of reference full budget
  fluid_budget:
    mode: percentage
    value: 60
  intervention_budget:
    mode: percentage
    value: 60
```

Or use predefined regimes:

| Regime | Blood / Fluid / Interventions | Purpose |
|:-------|:------------------------------|:--------|
| **R0** | 100% | Full resources (baseline) |
| **R1** | 60% | Moderate constraint |
| **R2** | 30% | Severe constraint |

Reference full budgets (per episode):
- Blood: 200 units
- Fluid: 80,000 mL
- Interventions: 120

## Behavior

1. `ResourceBudgetManager.apply(action)` downgrades actions that would exceed budget
2. Resources are **never silently granted** beyond budget
3. `info` dict reports usage, remaining budget, blocked/downgraded actions
4. All policies receive identical constraints via shared env factory

## Per-Action Costs

| Action | Blood | Fluid (mL) | Intervention |
|:------:|------:|-----------:|:------------:|
| 0 | 0 | 0 | 0 |
| 1 | 0 | 500 | 1 |
| 2 | 0 | 800 | 1 |
| 3 | 1 | 300 | 1 |
| 4 | 1 | 0 | 1 |
| 5 | 2 | 600 | 1 |

## Running Experiments

```bash
# Full R0/R1/R2 study
python experiments/run_experiment.py --config config/experiments/resource_full.yaml --benchmark-only

# Quick moderate constraint
python experiments/run_experiment.py --config config/experiments/resource_moderate.yaml --benchmark-only
```

Outputs → `results/resource_constraints_<timestamp>/`

## Metrics

- `blood_usage`, `fluid_usage`
- `resource_blocked_actions`
- `resource_exhaustion_events`
- Standard clinical metrics (mortality, survival time, organ damage)

## Trade-Off Analysis

Compare survival vs resource consumption across regimes. If Adaptive Safe PPO achieves lower mortality with higher resource use under R0 but fails under R2, report both — this is scientifically valuable.
