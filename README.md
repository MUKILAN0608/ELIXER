<div align="center">

# ELIXIR

**Emergency Learning Intelligence for eXtended Intensive Resuscitation**

*Safe RL under resource scarcity · graph-structured continuous-time physiology (P2B-CDE)*

<br/>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](#install)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](#install)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-pytest-0A9B73?style=for-the-badge)](#how-to-run)

<br/>

[Overview](#overview) · [Architecture](#architecture) · [Simulator](#simulator) · [Safe RL](#safe-rl--rc-safe-ppo) · [P2B-CDE](#elixir-p2b-cde) · [Install](#install) · [Run](#how-to-run) · [Reproduce](#reproduce) · [Docs](#documentation)

</div>

---

> **Simulation research only.** Results are from `TraumaDigitalTwin`. They are **not** clinically validated and must **not** be used for patient care, diagnosis, or deployment.

---

## Overview

ELIXIR is an open **simulation benchmark**, not a clinical product. Two layers share one environment and one safety controller.

<table>
<tr>
<td width="50%" valign="top">

### Safe RL
**RC-Safe-PPO** under limited blood, fluids, and missing vitals.

```bash
python scripts/train_resource_aware.py --curriculum mixed
```

[Main-track report →](docs/FINAL_RESEARCH_REPORT.md)

</td>
<td width="50%" valign="top">

### P2B-CDE
Physiological **graph + GNN + Neural CDE**, with physics / physiology / biology constraints.

```bash
python scripts/run_p2b_pipeline.py --stage dynamics
```

[P2B-CDE report →](docs/ELIXIR_P2B_FINAL_RESULTS.md)

</td>
</tr>
</table>

P2B does **not** replace the main-track baseline. Keep the two result sets separate.

---

## Architecture

```mermaid
flowchart LR
  subgraph Twin["Digital twin"]
    S[12-dim state]
  end
  subgraph Env["Gymnasium"]
    E[TraumaEnv]
    M[Resource + observation masks]
  end
  subgraph Sci["P2B-CDE — optional"]
    G[Physiological graph]
    N[GNN]
    C[Neural ODE / CDE]
    P[PINN · PhINN · BINN]
  end
  subgraph RL["Policy"]
    A[RC-Safe-PPO]
    H[5-level safety]
    X[6 discrete actions]
  end
  S --> E --> M
  M --> G --> N --> C --> P
  M --> A
  P --> A
  A --> H --> X
```

---

## Simulator

Gymnasium wrapper around **TraumaDigitalTwin**. Horizon **120** steps; death or timeout ends the episode.

<details>
<summary><b>12-dimensional state</b></summary>

| # | Variable | # | Variable |
|--:|:---------|--:|:---------|
| 0 | Blood pressure | 6 | Urine output |
| 1 | Heart rate | 7 | Organ stress |
| 2 | SpO₂ | 8 | Systemic reserve |
| 3 | Lactate | 9 | Microcirculation |
| 4 | Blood loss | 10 | Shock index |
| 5 | GCS | 11 | Mortality risk |

</details>

<br/>

| Action | Intervention |
|:------:|:-------------|
| 0 | No treatment |
| 1 | Fluid bolus |
| 2 | Fluid + low-dose vasopressor |
| 3 | Blood + vasopressor |
| 4 | Transfusion pack |
| 5 | Full resuscitation |

**Study constraints**

| Axis | Levels | Role |
|:-----|:-------|:-----|
| Resources | R0 (full) · R1 · R2 | Budgets on blood / fluids / related interventions |
| Observations | 100% · 75% · 50% · 25% | Masked vitals; derived channels are not independent observations |
| Safety | 5 layers | Validation → clinical → physiology → risk → emergency override |

Scenarios and phenotypes live in `simulator/` and `config/`.

---

## Safe RL — RC-Safe-PPO

Adaptive Safe PPO with a **mixed resource curriculum**, optional transformer history, and safety **inside** the learning loop.

| | |
|:--|:--|
| Algorithm | `rl/algorithms/adaptive_safe_ppo.py` |
| Resource wrapper | `rl/algorithms/resource_constrained_safe_ppo.py` |
| Train | `config/train_resource_aware_mixed.yaml` |
| Protocol | `config/protocols/main_track.yaml` |
| Checkpoint *(local, not in git)* | `models/resource_aware_mixed/adaptive_safe_ppo.zip` |
| Provenance | [docs/RC_SAFE_PPO_PROVENANCE.md](docs/RC_SAFE_PPO_PROVENANCE.md) |

**Protected baseline** — do not overwrite with P2B runs:

| Policy | Condition | Mortality |
|:-------|:----------|----------:|
| **RC-Safe-PPO** | R0, full obs (canonical) | **41.6%** |
| **RC-Safe-PPO** | Separate 5-seed eval | **36.8% ± 14.6%** |
| Heuristic | Same canonical protocol | 58.0% |

Harness baselines: random, heuristic / expert, PPO, DQN. Optional hybrid modules in the tree are **not** the P2B-CDE claim.

---

## ELIXIR-P2B-CDE

**Graph-Structured Physics–Physiology–Biology Informed Neural CDE** for resource-constrained Safe RL.

```mermaid
flowchart TB
  ST[Observed state] --> GR[Physiological graph]
  GR --> GNN[GNN — GraphSAGE / GAT]
  GNN --> DYN[Neural ODE or Neural CDE]
  DYN --> CON["PINN · PhINN · BINN"]
  CON --> LAT[Predicted state / latent]
  LAT --> ADP[Policy adapter]
  ADP --> PPO[RC-Safe-PPO]
  PPO --> SAF[Safety controller]
  SAF --> ACT[Intervention]
```

| Module | Code | Notes |
|:-------|:-----|:------|
| Graphs | `models/p2b_graph.py` | `configs/physiological_graph.yaml`, `configs/biological_graph.yaml` |
| GNN | `models/physiological_gnn.py` | GAT or GraphSAGE |
| Neural ODE | `models/neural_ode.py` | RK4 / Euler |
| Neural CDE | `models/neural_cde.py` | Variant **H** |
| PINN | `models/pinn_constraints.py` | Bounds + shock-index identity |
| PhINN | `models/phinn_constraints.py` | Monotonic vital priors |
| BINN | `models/binn_constraints.py` | Biological cascade |
| Stack | `models/scientific_dynamics.py` | `P2BComponents.for_variant` |
| Adapter | `models/p2b_policy_adapter.py` | Reconstructs masked state |

### Ablation ladder

```text
A  RC-Safe-PPO
B  Neural ODE
C  GNN + ODE
D  C + PINN
E  C + PhINN
F  C + BINN
G  Full P2B  (GNN + ODE + PINN + PhINN + BINN)
H  Full P2B + Neural CDE
```

**Protocol** (`configs/p2b.yaml`): trajectory split **60 / 20 / 20** (no timestep leakage) · seeds `42–46` · constraint weights on **validation only**.

| Metric | What it measures |
|:-------|:-----------------|
| RMSE / MAE | One-step and multi-step prediction |
| PCE · PhCE · BCE | Physics / physiology / biology consistency *(lower is better)* |
| Mortality · survival time | Downstream RL |
| Safety · resource use | Downstream RL |

**Audits before citing CDE or SCD**

[Leakage](docs/CDE_LEAKAGE_AUDIT.md) · [Physics](docs/PHYSICS_CONSISTENCY_AUDIT.md) · [Physiology](docs/PHYSIOLOGICAL_CONSISTENCY_AUDIT.md) · [Biology](docs/BIOLOGICAL_CONSISTENCY_AUDIT.md) · [SCD](docs/SCD_AUDIT.md) *(SCD is not a reliability score as defined)*

### Validated snapshot

Source of truth: [docs/ELIXIR_P2B_FINAL_RESULTS.md](docs/ELIXIR_P2B_FINAL_RESULTS.md) · `results/p2b/`

| Result | Finding |
|:-------|:--------|
| **Neural CDE (5 seeds)** | 20-step RMSE **31.4 ± 3.9 → 6.5 ± 2.7** (~**79%** reduction). 1-step ≈ 2.4 for both. Cite a **percentage**, not “N× better”. |
| **PhINN / BINN** | PhCE / BCE ~0.020 → ~0.003 |
| **GNN** | Does **not** improve one-step RMSE |
| **Downstream RL** | Mixed vs RC-Safe-PPO; **not statistically significant** |
| **Resource robustness** | **Not supported** |

| Hypotheses | Status |
|:-----------|:------:|
| H2 CDE · H3–H5 consistency | ![SUPPORTED](https://img.shields.io/badge/SUPPORTED-2ea44f) |
| H6–H7 partial-obs RL · H10 shift | ![PARTIAL](https://img.shields.io/badge/PARTIALLY%20SUPPORTED-d4a017) |
| H1 GNN RMSE · H8 resource · H9 SCD | ![NOT](https://img.shields.io/badge/NOT%20SUPPORTED-c41e3a) |

---

## Install

Run everything from **this folder** (`main.py` + `requirements.txt`).

```bash
python -m venv .venv
# Windows:     .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
pytest tests/ -q
```

<details>
<summary>Optional dashboard</summary>

```bash
cd visualization/react-dashboard
npm install
```

</details>

---

## How to run

```bash
python main.py --mode demo
python scripts/train_and_benchmark.py --config config/quick_train.yaml
pytest tests/ -q
pytest tests/test_p2b.py -q
```

<details>
<summary>Dashboard</summary>

```powershell
.\scripts\start_api.ps1
```

```bash
cd visualization/react-dashboard && npm run dev
```

| Service | URL |
|:--------|:----|
| UI | http://localhost:5173 |
| API | http://127.0.0.1:8000/docs |

```bash
streamlit run visualization/dashboard.py
```

</details>

---

## Reproduce

<table>
<tr>
<td width="50%" valign="top">

**Main-track Safe RL**

```bash
python scripts/train_resource_aware.py \
  --curriculum mixed --timesteps 100000
python scripts/run_main_track_benchmark.py
python publication/generate_results.py
```

→ `publication/tables/`  
→ [FINAL_RESEARCH_REPORT.md](docs/FINAL_RESEARCH_REPORT.md)

</td>
<td width="50%" valign="top">

**P2B-CDE**

```bash
python scripts/run_p2b_pipeline.py --stage dynamics
python scripts/run_p2b_pipeline.py --stage rl
python publication/generate_final_p2b_results.py
```

→ `results/p2b/` · `publication/p2b_tables/`  
RL stage needs the local RC-Safe-PPO zip.

</td>
</tr>
</table>

If the checkpoint is missing, **stop**. Do not fabricate it. Train with the mixed-curriculum script or read [provenance](docs/RC_SAFE_PPO_PROVENANCE.md).

---

## Repository layout

```text
ELIXER/
├── simulator/        Digital twin
├── env/              Gymnasium + resource / observation constraints
├── rl/               RC-Safe-PPO, rewards, baselines
├── safety/           Hierarchical safety
├── models/*.py       P2B modules   (*.zip / *.pt gitignored)
├── evaluation/       Metrics and statistics
├── experiments/      Study scripts
├── configs/          P2B YAML
├── config/           Training + protocols
├── scripts/          Pipelines
├── publication/      Tables and figures
├── results/          Measured JSON
├── tests/
├── docs/             Reports — start at docs/README.md
└── visualization/    FastAPI + React / Streamlit
```

<details>
<summary>Config files</summary>

| File | Use |
|:-----|:----|
| `config/quick_train.yaml` | Smoke training |
| `config/train_resource_aware_mixed.yaml` | RC-Safe-PPO (mixed R0–R2) |
| `config/protocols/main_track.yaml` | Canonical eval |
| `config/experiments/*.yaml` | Resource, observation, safety, multiseed |
| `configs/p2b.yaml` | P2B master |
| `configs/physiological_graph.yaml` | Graph on the 12-dim state |
| `configs/biological_graph.yaml` | Cascade + monotonic priors |

</details>

---

## Documentation

| | |
|:--|:--|
| Index | [docs/README.md](docs/README.md) |
| Main-track | [FINAL_RESEARCH_REPORT.md](docs/FINAL_RESEARCH_REPORT.md) |
| P2B-CDE | [ELIXIR_P2B_FINAL_RESULTS.md](docs/ELIXIR_P2B_FINAL_RESULTS.md) |
| Claims | [CLAIM_AUDIT.md](docs/CLAIM_AUDIT.md) · [P2B_CLAIM_AUDIT.md](docs/P2B_CLAIM_AUDIT.md) |
| Hypotheses | [P2B_HYPOTHESES.md](docs/P2B_HYPOTHESES.md) |
| Model card | [MODEL_CARD.md](docs/MODEL_CARD.md) |

**Do not claim:** clinical validation, clinical deployment, improved patient outcomes, or a **significant** P2B mortality reduction.

If a new run disagrees with a report, keep the measurement and regenerate from JSON (`publication/generate_final_p2b_results.py`). Do not edit numbers by hand.

---

## Limitations

- Simulator only — no real EHR or clinician comparison.
- Heuristic / expert policies are algorithms, not humans.
- RL uses few seeds and high variance; small mortality effects are under-powered.
- Checkpoints (`models/**/*.zip`) are **not** on GitHub; train or copy them locally.
- Strongest P2B evidence is **long-horizon CDE** and **consistency errors**, not Safe-RL mortality.

---

<div align="center">

### Citation

</div>

```bibtex
@software{elixir2026,
  title  = {ELIXIR: Emergency Learning Intelligence for eXtended Intensive Resuscitation},
  author = {Mukilan A.M},
  year   = {2026},
  url    = {https://github.com/MUKILAN0608/ELIXER}
}
```

<div align="center">

**MIT License** · [LICENSE](LICENSE)

*Simulator study · Not for clinical use*

</div>
