# ELIXIR-P2B-CDE — Final Reviewer Simulation

_Generated 2026-08-26T11:51:21.307238._ Simulation-only system.

## Reviewer 1 — Safe RL

**Strengths:** trained RC-Safe-PPO baseline validated against historical performance; honest reporting of non-significant RL effects; safety controller retained.
**Weaknesses:** at full observation P2B does not beat the baseline; 5 seeds are under-powered given seed SD ~0.19.
- Does P2B improve RL? **PARTIALLY SUPPORTED** — obs0.75 G-A=-0.053; obs0.5 G-A=+0.013; obs0.25 G-A=+0.040 (n.s.).
- Fair comparison? Yes — same trained policy, same env, same safety controller.
- Are 5 seeds enough? **No** for small effects; CIs overlap.
- Statistically significant? **No** (paired p>0.05).
- Does resource scarcity help? **No** (H8 NOT SUPPORTED).
- Likely score: **5–6/10** for the RL contribution alone.

## Reviewer 2 — Scientific ML

**Strengths:** Neural CDE long-horizon result is large and reproduced across 5 seeds; explicit leakage audit; PhINN/BINN consistency gains are clear.
**Weaknesses:** GNN hurts one-step RMSE; consistency ablations mostly single-seed.
- CDE reproducible? **SUPPORTED** — 5-seed h20: ODE 31.4 -> CDE 6.5 (79% reduction).
- Data leakage? **No** — see `docs/CDE_LEAKAGE_AUDIT.md` (causal control path, trajectory split).
- Physics constraints meaningful? **SUPPORTED**; PhINN **SUPPORTED**; BINN **SUPPORTED**.
- Why does GNN hurt one-step RMSE? Added capacity without predictive benefit on this state.
- Likely score: **7/10** (CDE + consistency are solid).

## Reviewer 3 — Physiology / Healthcare AI

**Strengths:** constraints are directional, simulator-scoped, and documented with provenance; no invented mechanisms; clinical claims explicitly forbidden.
**Weaknesses:** simulation-only; physiological priors are soft/monotonic, not mechanistic.
- Relationships valid? Yes as *directional priors* over simulated variables.
- Biological priors justified? Traceable to `biological_graph.yaml`.
- Simulation-only? **Yes** — stated throughout.
- Clinical relevance overstated? **No** — no clinical claims made.
- Generalizes? Distribution-shift **PARTIALLY SUPPORTED** (single seed).
- Likely score: **6–7/10**.

## Consensus

Reframe as a **scientific-ML reliability** paper (CDE long-horizon + consistency), with the RL/resource/SCD results reported as honest negatives/nulls. Workshop-appropriate; not a clinical claim.