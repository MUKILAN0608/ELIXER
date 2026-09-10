# ELIXIR-P2B Adversarial Review Simulation

Simulated pre-submission review (spec §39). Numbers referenced here are produced
by `publication/generate_p2b_results.py` from `results/p2b/*.json`. Simulation-only system.

---

## Reviewer 1 — Safe RL / Machine Learning

**Assessment focus:** novelty, baselines, fairness, RL rigor.

- *Why is the GNN necessary?* The physiological graph injects known organ-system
  structure; ablation variant C (GNN+ODE) vs B (ODE only) isolates its effect on
  representation quality (`constraint_metrics.json`).
- *Are comparisons fair?* All variants share the same RC-Safe-PPO checkpoint,
  environment, reward, episode budget, and seed set (spec §17). Parameter counts
  and latency are reported (Table 8).
- *Is there leakage?* Splits are trajectory-level (`trajectory_split`), never
  time-point level; the model never consumes future observations.

**Likely concern:** Under full observation the adapter is near-identity, so P2B
should match — not beat — RC-Safe-PPO. That is the honest expectation and is
reported, not hidden.

## Reviewer 2 — Computational Physiology / Healthcare AI

**Assessment focus:** correctness of physiology, clinical claims.

- *Are the biological priors valid?* Every node/edge in `physiological_graph.yaml`
  and `biological_graph.yaml` maps to a real simulator variable; no invented
  pathways. Monotonic priors are documented.
- *Clinical claims?* None. The claim audit explicitly forbids clinical-safety,
  clinical-validation, and patient-outcome claims.
- *Consistency metrics meaningful?* PCE/PhCE/BCE are reported separately (spec §13),
  not fused into a single opaque score.

## Reviewer 3 — Scientific ML / Neural Differential Equations

**Assessment focus:** ODE/CDE correctness, what each constraint adds.

- *Established solver?* torchdiffeq (`dopri5`/`rk4`) with a differentiable RK4
  fallback; `RESULT_PROVENANCE.json` records solver availability.
- *What does PINN add beyond the ODE?* Compare D vs C physics consistency (PCE).
- *What does PhINN add beyond PINN?* Compare E vs C physiological consistency (PhCE).
- *What does BINN add beyond PhINN?* Compare F vs C biological consistency (BCE).
- *Does better prediction improve RL?* Tested directly in `partial_observation.json`;
  the paper reports the honest answer (Case in spec §53).

**Likely concern:** ODE numerical stability over 20-step rollout — reported as
rollout drift in `multistep_dynamics.json`.

## Consolidated questions (spec §39)

1. GNN necessity → ablation C vs B
2. ODE/CDE necessity → multistep B/H vs residual
3. PINN beyond ODE → D vs C (PCE)
4. PhINN beyond PINN → E vs C (PhCE)
5. BINN beyond PhINN → F vs C (BCE)
6. Biological priors valid → graph provenance
7. Prediction → RL → partial_observation.json
8. Partial observation → primary 5-seed test
9. Resource scarcity → resource_robustness.json
10. Too complex? → Table 8 cost vs benefit
11. Fair comparisons → shared checkpoint/protocol
12. Leakage → trajectory-level split test
13. Statistical validity → Fisher exact + paired seed tests
14. Generalization → distribution_shift.json

## Meta-review (pre-experiment expectation)

Accept as a **rigorous scientific-ML study** if: (a) scientific constraints
measurably improve dynamics consistency, and (b) the partial-observation result
is honestly reported whether positive or negative. A negative downstream RL
result is explicitly acceptable (spec §53).
