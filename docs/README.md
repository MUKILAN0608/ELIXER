# ELIXIR documentation index

Read this first, then open the linked file. Many reports in this folder are **historical or intermediate**; the canonical documents are listed below.

**Simulation-only.** Nothing here is a clinical claim.

---

## Start here

| Document | Use |
|:---------|:----|
| [../README.md](../README.md) | Project overview, setup, headline results |
| [MODEL_CARD.md](MODEL_CARD.md) | Intended use and limitations |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System design |
| [EXPERIMENT_GUIDE.md](EXPERIMENT_GUIDE.md) | How to train and evaluate |
| [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | Seeds, configs, artifacts |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Development standards |

---

## Main-track Safe RL (RC-Safe-PPO)

Protected baseline: **RC-Safe-PPO mortality 41.6%** (canonical) / **36.8% ± 14.6%** (separate 5-seed). Do not overwrite these with P2B numbers.

| Document | Use |
|:---------|:----|
| [FINAL_RESEARCH_REPORT.md](FINAL_RESEARCH_REPORT.md) | Main-track report |
| [CLAIM_AUDIT.md](CLAIM_AUDIT.md) | What may and may not be claimed |
| [RC_SAFE_PPO_PROVENANCE.md](RC_SAFE_PPO_PROVENANCE.md) | Checkpoint path, hash, sanity eval |
| [PREREGISTRATION.md](PREREGISTRATION.md) | Evaluation protocol |
| [RESOURCE_CONSTRAINTS.md](RESOURCE_CONSTRAINTS.md) | R0 / R1 / R2 regimes |
| [HISTORICAL_RESULTS.md](HISTORICAL_RESULTS.md) | Deprecated numbers (do not cite) |
| [NEURIPS_MAIN_TRACK.md](NEURIPS_MAIN_TRACK.md) | Main-track framing |

---

## ELIXIR-P2B-CDE (scientific representation)

Graph → GNN → Neural CDE → physics / physiology / biology constraints → RC-Safe-PPO.

| Document | Use |
|:---------|:----|
| [ELIXIR_P2B_FINAL_RESULTS.md](ELIXIR_P2B_FINAL_RESULTS.md) | **Canonical P2B validation report** |
| [P2B_HYPOTHESES.md](P2B_HYPOTHESES.md) | H1–H10 classification |
| [P2B_CLAIM_AUDIT.md](P2B_CLAIM_AUDIT.md) | Allowed vs forbidden claims |
| [ELIXIR_P2B_FINAL_REVIEW.md](ELIXIR_P2B_FINAL_REVIEW.md) | Simulated reviewer responses |
| [CDE_LEAKAGE_AUDIT.md](CDE_LEAKAGE_AUDIT.md) | Causal CDE / no future leakage |
| [PHYSICS_CONSISTENCY_AUDIT.md](PHYSICS_CONSISTENCY_AUDIT.md) | PCE formula |
| [PHYSIOLOGICAL_CONSISTENCY_AUDIT.md](PHYSIOLOGICAL_CONSISTENCY_AUDIT.md) | PhCE formula |
| [BIOLOGICAL_CONSISTENCY_AUDIT.md](BIOLOGICAL_CONSISTENCY_AUDIT.md) | BCE formula |
| [SCD_AUDIT.md](SCD_AUDIT.md) | Why SCD is **not** a reliability signal |
| [FINAL_RESEARCH_SCORE.md](FINAL_RESEARCH_SCORE.md) | Evidence-based score (includes P2B-CDE) |

Earlier drafts (`ELIXIR_P2B_RESULTS.md`, `ELIXIR_P2B_REVIEW_SIMULATION.md`) are superseded by the **FINAL_** files.

---

## PINN extension (historical)

PINN reconstruction experiments are a **separate** line of work. Do not mix PINN mortality tables with P2B-CDE tables.

| Document | Use |
|:---------|:----|
| [ELIXIR_PINN_MAIN_BENCHMARK.md](ELIXIR_PINN_MAIN_BENCHMARK.md) | PINN benchmark |
| [PINN_PHYSICS_FORMULATION.md](PINN_PHYSICS_FORMULATION.md) | Physics residual |
| [ELIXIR_PINN_CLAIM_AUDIT.md](ELIXIR_PINN_CLAIM_AUDIT.md) | PINN claims |

---

## Audits and stress tests

| Document | Use |
|:---------|:----|
| [RESEARCH_AUDIT.md](RESEARCH_AUDIT.md) | Repository audit |
| [RESULT_VALIDITY_AUDIT.md](RESULT_VALIDITY_AUDIT.md) | Mortality validity |
| [RESULT_PROVENANCE.md](RESULT_PROVENANCE.md) | Result lineage |
| [PARTIAL_OBSERVABILITY_AUDIT.md](PARTIAL_OBSERVABILITY_AUDIT.md) | Observation masking |
| [SAFETY_STRESS_TEST.md](SAFETY_STRESS_TEST.md) | Safety controller |
| [SIMULATOR_VALIDATION.md](SIMULATOR_VALIDATION.md) | Digital twin checks |
| [REWARD_AUDIT.md](REWARD_AUDIT.md) | Reward function |
| [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md) | Negative results |

---

## Generated artifacts (not docs)

| Path | Contents |
|:-----|:---------|
| `results/p2b/*.json` | Measured P2B experiment outputs |
| `publication/p2b_tables/` | CSV + LaTeX tables |
| `publication/p2b_figures/` | Figures from JSON |
| `publication/tables/` | Main-track tables |
