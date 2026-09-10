# NeurIPS GlobalSouthAI 2026 — Submission Package



## Title (recommended)



**RC-Safe-PPO: Resource-Constrained Safe Reinforcement Learning for Trauma Resuscitation under Partial Observability**



## Venue



GlobalSouthAI @ NeurIPS 2026 — *Rethinking AI for and from the Global South*



## Core contribution



We introduce **RC-Safe-PPO** with hierarchical safety, Belief Transformer encoding, and mixed resource curriculum training. Our **canonical primary protocol** (`config/protocols/main_track.yaml`) evaluates under coupled resource scarcity and derived-state observation masking. Open benchmark with pre-registration, multiseed statistics, and automated claim classification.



## Primary results (canonical — `publication/tables/table1_main_benchmark.md`)



| Setting | Heuristic | Model A | **RC-Safe-PPO** | RC-Safe-PPO++ |

|:--------|----------:|--------:|----------------:|--------------:|

| R0 (full obs) | 58.0% | 65.6% | **41.6%** | 82.8% |

| R1 (60% budget) | 100% | 100% | 100% | 100% |

| R0 (50% obs) | 77.6% | 78.0% | 84.8% | 88.8% |



RC-Safe-PPO wins at R0 full obs only. RC-Safe-PPO++ (coupled curriculum) **regressed** — negative ablation.



## Supported claims



1. Resource curriculum training improves RL at R0 full obs (41.6% vs 58.0% heuristic, p < 0.001)

2. Safety controller causally reduces mortality (ablation A→D: 100%→62%)

3. Derived observation masking validated (see `PARTIAL_OBSERVABILITY_AUDIT.md`)

4. Open reproducible benchmark with 17 study types



## Not supported



1. Clinical deployment or real-patient validation

2. Universal superiority over heuristics

3. Near-zero mortality

4. Coupled curriculum improvement (RC-Safe-PPO++ regressed)



## Reproduce



```bash

cd c:\ELIXER\ELIXER

python publication/generate_results.py

python scripts/run_main_track_benchmark.py

```



## Paper



- Workshop: [`paper/ELIXIR_GlobalSouthAI.tex`](../paper/ELIXIR_GlobalSouthAI.tex)

- Main track: [`paper/ELIXIR_NeurIPS_MainTrack.tex`](../paper/ELIXIR_NeurIPS_MainTrack.tex)



## Checklist



- [x] Pre-registration (`docs/PREREGISTRATION.md`)

- [x] Multiseed evaluation (5 seeds)

- [x] Canonical protocol (`config/protocols/main_track.yaml`)

- [x] Experiment registry + canonical CSV

- [x] RC-Safe-PPO++ trained + evaluated (negative ablation documented)

- [x] Claim audit auto-generated

- [ ] Author names + anonymous repo URL

- [ ] External validation (main-track gap)



## Reviewer defense



**Q: Why simulation?** Methodological benchmark; not clinical.



**Q: Heuristic beats RL?** True unconstrained (54.4% vs 56.8%); RC-Safe-PPO wins R0 full obs only.



**Q: 41.6% vs 82.8%?** Different models — see `docs/RESULT_PROVENANCE.md`.



**Q: 1% mortality?** Retracted — see `docs/HISTORICAL_RESULTS.md`.

