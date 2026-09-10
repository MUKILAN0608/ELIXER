# ELIXIR-PINN Research Questions

Simulation-only study. All questions are evaluated in the ELIXIR trauma digital twin — not clinical deployment.

## RQ1 — Nominal performance

Does physics-informed transition modeling improve the performance of Safe RL under nominal conditions (R0, full observation)?

**Operationalization:** Compare variant A (RC-Safe-PPO) vs C (PINN reconstruction) and E (PINN shield) on mortality @ R0 full, 5 seeds.

## RQ2 — Partial observability

Does physics-informed modeling improve robustness under partial observability?

**Operationalization:** Compare mortality degradation A vs C @ observation availability 0.5 (derived masking).

## RQ3 — Uncertainty and safety

Does uncertainty-aware physics prediction reduce unsafe or physiologically implausible actions?

**Operationalization:** Shield intervention rate (SIR), constraint violations, physics violation rate (PVR) for variant D vs A.

## RQ4 — Resource scarcity

Does physics-informed Safe RL degrade more gracefully under resource scarcity?

**Operationalization:** Robustness degradation D = stress mortality − nominal mortality across R0 vs R1 regimes.

## RQ5 — Physics-aware shielding

Does physics-aware action shielding reduce safety violations without destroying useful policy behavior?

**Operationalization:** Policy agreement rate vs SVR for variant E; mortality delta vs A.

## RQ6 — State reconstruction

Does physics-informed state reconstruction improve performance when observations are incomplete or delayed?

**Operationalization:** Partial-obs benchmark with PINN reconstructor (variant C) vs belief heuristic and RC-Safe-PPO.

## RQ7 — Cost–benefit

Does the added physics-informed complexity provide enough benefit to justify its computational cost?

**Operationalization:** Training runtime (`train_metadata.json`), inference overhead, and measurable robustness/safety gains (H10).

---

**Evidence sources:** `results/pinn/main_benchmark.json`, `results/pinn/robustness.json`, `docs/ELIXIR_PINN_MAIN_BENCHMARK.md`
