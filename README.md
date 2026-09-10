<div align="center">

# ELIXIR

**Emergency Learning Intelligence for eXtended Intensive Resuscitation**

Simulation platform for **resource-constrained Safe RL** and a **graph-structured, continuous-time** physiological representation (ELIXIR-P2B-CDE).

[![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)](#setup)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](#setup)
[![License](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

[Setup](#setup) · [Quick start](#quick-start) · [Results](#results) · [Reproduce](#reproduce) · [Docs](docs/README.md)

</div>

---

## What this is

ELIXIR is an **open research benchmark**, not a clinical product.

It studies two related questions:

1. **Safe RL:** Can a safety-constrained policy (RC-Safe-PPO) remain useful when **resources** and **observations** are limited?
2. **Scientific representation (P2B-CDE):** Can a **physiological graph + GNN + Neural CDE**, constrained by physics / physiology / biology, improve **state prediction** (and, if at all, downstream RL) under those limits?

> **Simulation only.** Results come from `TraumaDigitalTwin`. They are **not** clinically validated and must **not** be used for patient care.

---

## Headline results (honest)

### Protected main-track baseline (do not overwrite)

| Policy | Condition | Mortality |
|:-------|:----------|----------:|
| **RC-Safe-PPO** | R0, full observation (canonical) | **41.6%** |
| **RC-Safe-PPO** | Separate 5-seed eval | **36.8% ± 14.6%** |
| Heuristic | R0, full observation | 58.0% |

Checkpoint (validated): `models/resource_aware_mixed/adaptive_safe_ppo.zip`  
Provenance: [`docs/RC_SAFE_PPO_PROVENANCE.md`](docs/RC_SAFE_PPO_PROVENANCE.md)

### ELIXIR-P2B-CDE (validated)

**Strongest result — Neural CDE long-horizon prediction (5 seeds 42–46):**

| Variant | 1-step RMSE | 20-step RMSE |
|:--------|------------:|-------------:|
| B — Neural ODE | 2.39 ± 0.16 | 31.4 ± 3.9 |
| H — P2B + Neural CDE | 2.37 ± 0.26 | **6.5 ± 2.7** |

→ **79% reduction** in 20-step RMSE (not “8× better”). Leakage audit: [`docs/CDE_LEAKAGE_AUDIT.md`](docs/CDE_LEAKAGE_AUDIT.md).

**Scientific consistency (held-out, seed 42):** PhINN/BINN cut PhCE/BCE from ~0.020 → ~0.003. GNN does **not** improve one-step RMSE.

**Downstream RL (trained RC-Safe-PPO, 5 seeds):** P2B vs baseline mortality is **mixed and not statistically significant**. Resource robustness is **not supported**. SCD is **not** a reliability indicator (definitional artifact).

Full report: [`docs/ELIXIR_P2B_FINAL_RESULTS.md`](docs/ELIXIR_P2B_FINAL_RESULTS.md)  
Hypotheses: [`docs/P2B_HYPOTHESES.md`](docs/P2B_HYPOTHESES.md)

| ID | Hypothesis | Status |
|:---|:-----------|:-------|
| H2 | Neural CDE improves long-horizon prediction | **SUPPORTED** |
| H3–H5 | PINN / PhINN / BINN improve consistency | **SUPPORTED** |
| H6–H7, H10 | Partial-obs RL / shift | **PARTIALLY SUPPORTED** |
| H1, H8, H9 | GNN RMSE / resource robustness / SCD | **NOT SUPPORTED** |

---

## Architecture

```text
TraumaDigitalTwin  →  12-dim state  →  Gymnasium env  →  5-level safety controller
                                                              ↓
Main track:  RC-Safe-PPO  (optional Belief Transformer history stack)

P2B-CDE:     Physiological graph → GNN → Neural ODE/CDE
             → physics / physiology / biology losses
             → scientific latent  →  same RC-Safe-PPO + safety layer
```

**Action space (6 discrete):** none · fluid · fluid+vasopressor · blood+vaso · transfusion pack · full resuscitation.

**State (12):** BP, HR, SpO₂, lactate, blood loss, GCS, urine, organ stress, reserve, microcirculation, shock index, mortality risk.

---

## Setup

Run **all commands from this directory** (`ELIXER/`, the folder that contains `main.py`).

```bash
cd ELIXER
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Unix:     source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -q
```

**Requires:** Python 3.10+, PyTorch 2.0+, Gymnasium, Stable-Baselines3.

Optional dashboard:

```bash
cd visualization/react-dashboard
npm install
```

---

## Quick start

```bash
# Tests
pytest tests/ -q

# Short training smoke test
python scripts/train_and_benchmark.py --config config/quick_train.yaml

# Demo episode
python main.py --mode demo

# P2B unit tests
pytest tests/test_p2b.py -q
```

---

## Reproduce

### Main-track RC-Safe-PPO

```bash
python scripts/train_resource_aware.py --curriculum mixed --timesteps 100000
python scripts/run_main_track_benchmark.py
python publication/generate_results.py
```

Config: `config/train_resource_aware_mixed.yaml`  
Protocol: `config/protocols/main_track.yaml`

### ELIXIR-P2B-CDE

```bash
# Dynamics, multi-step, shift, data-efficiency
python scripts/run_p2b_pipeline.py --stage dynamics

# 5-seed RL (needs the validated checkpoint above)
python scripts/run_p2b_pipeline.py --stage rl

# Publication tables / figures / hypothesis labels
python publication/generate_final_p2b_results.py
```

Config: `configs/p2b.yaml`  
Graphs: `configs/physiological_graph.yaml`, `configs/biological_graph.yaml`  
Measured JSON: `results/p2b/`  
Tables: `publication/p2b_tables/`

Do **not** invent checkpoints. If `models/resource_aware_mixed/adaptive_safe_ppo.zip` is missing, stop and see the provenance doc.

---

## Project layout

```text
ELIXER/
├── simulator/          Digital twin (CV, O₂, hemorrhage, lactate, organs)
├── env/                Gymnasium trauma environment
├── rl/                 Adaptive Safe PPO, transformer features, rewards
├── safety/             Hierarchical safety controller
├── models/             Checkpoints (gitignored) + P2B Python modules
│   ├── scientific_dynamics.py
│   ├── neural_ode.py / neural_cde.py
│   ├── pinn_constraints.py / phinn_constraints.py / binn_constraints.py
│   └── p2b_policy_adapter.py
├── evaluation/         Dynamics, constraints, RL, statistics
├── experiments/        Main-track + P2B experiment scripts
├── configs/            P2B YAML (graphs, p2b.yaml)
├── config/             Main-track training / protocol YAML
├── scripts/            Pipelines (train, benchmark, P2B, PINN)
├── publication/        Auto-generated tables and figures
├── results/            Measured JSON (p2b/, main-track, …)
├── tests/              Unit and integration tests
└── docs/               See docs/README.md
```

---

## Documentation

Organised index: **[`docs/README.md`](docs/README.md)**

| If you want… | Open |
|:-------------|:-----|
| Setup and claims | this README + [MODEL_CARD.md](docs/MODEL_CARD.md) |
| Main-track paper numbers | [FINAL_RESEARCH_REPORT.md](docs/FINAL_RESEARCH_REPORT.md) |
| P2B-CDE validation | [ELIXIR_P2B_FINAL_RESULTS.md](docs/ELIXIR_P2B_FINAL_RESULTS.md) |
| What is allowed to claim | [CLAIM_AUDIT.md](docs/CLAIM_AUDIT.md), [P2B_CLAIM_AUDIT.md](docs/P2B_CLAIM_AUDIT.md) |
| Checkpoint hash | [RC_SAFE_PPO_PROVENANCE.md](docs/RC_SAFE_PPO_PROVENANCE.md) |

---

## Dashboards (optional)

```powershell
# API (from this directory)
.\scripts\start_api.ps1

# UI
cd visualization/react-dashboard
npm run dev
```

Dashboard: http://localhost:5173 · API: http://127.0.0.1:8000/docs

```bash
streamlit run visualization/dashboard.py
```

---

## Limitations

- Simulator-only; no real EMR / clinician comparison.
- Expert and heuristic baselines are **algorithms**, not humans.
- P2B RL comparisons use 5 seeds with high variance; small mortality effects are under-powered.
- Neural CDE long-horizon is the robust scientific-ML result; **do not** headline an RL mortality win.
- Never claim clinical safety, deployment, or patient-outcome improvement.

---

## Citation

```bibtex
@software{elixir2026,
  title  = {ELIXIR: Emergency Learning Intelligence for eXtended Intensive Resuscitation},
  author = {Mukilan A.M},
  year   = {2026},
  url    = {https://github.com/MUKILAN0608/ELIXER}
}
```

---

## License

MIT — see [LICENSE](LICENSE).
