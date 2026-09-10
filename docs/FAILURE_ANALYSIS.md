# Failure Analysis — Trajectory Archetypes

> Explains **why** models fail, not just that they fail. Simulation-only.

## Successful

**Outcome:** SURVIVAL at step 120
**Failure class:** unknown
**Why:** Policy maintains hemodynamics within safe bounds; low organ damage trajectory.

- Safety overrides: 0
- Resource blocks: 0
- Trajectory length: 120 steps

## Resource Exhaustion

**Outcome:** SURVIVAL at step 120
**Failure class:** resource_exhaustion
**Why:** Blood/fluid budgets depleted; actions blocked → passive deterioration.

- Safety overrides: 0
- Resource blocks: 68
- Trajectory length: 120 steps

## Partial Observation

**Outcome:** SURVIVAL at step 120
**Failure class:** resource_exhaustion
**Why:** Derived vitals masked; policy acts on stale/belief state → delayed response.

- Safety overrides: 0
- Resource blocks: 19
- Trajectory length: 120 steps

## Safety Intervention

**Outcome:** DEATH at step 99
**Failure class:** policy_failure
**Why:** Proposed aggressive action overridden; safety preserves stability at cost of speed.

- Safety overrides: 0
- Resource blocks: 0
- Trajectory length: 99 steps

## Distribution Shift

**Outcome:** DEATH at step 47
**Failure class:** policy_failure
**Why:** Elderly frail phenotype shifts physiology; policy trained on mixed phenotypes underperforms.

- Safety overrides: 0
- Resource blocks: 0
- Trajectory length: 47 steps

## Scenario Shift

**Outcome:** SURVIVAL at step 120
**Failure class:** unknown
**Why:** Septic complications scenario exceeds heuristic protocol assumptions.

- Safety overrides: 0
- Resource blocks: 0
- Trajectory length: 120 steps
