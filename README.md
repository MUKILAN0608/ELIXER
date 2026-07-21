<div align="center">

# ELIXIR

**Emergency Learning Intelligence for eXtended Intensive Resuscitation**

*Research-grade digital twin + safe reinforcement learning for trauma resuscitation*

<br>

[![Tests](https://img.shields.io/badge/tests-28%20passing-brightgreen?style=for-the-badge)](#running-tests)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)](#setup)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](#setup)
[![License](https://img.shields.io/badge/license-MIT-lightgrey?style=for-the-badge)](LICENSE)

[Quick Start](#quick-start) · [Results](#benchmark-results) · [Metrics](#evaluation-metrics) · [Dashboard](#dashboards) · [Docs](#documentation)

</div>

---

## Overview

ELIXIR simulates critically injured patients as **coupled physiological digital twins** and trains **Adaptive Safe PPO** policies to optimize trauma resuscitation — fluids, vasopressors, transfusion, and oxygen — under a **5-level hierarchical safety architecture**.

The platform is built for **reproducible research**: configurable experiments, publication-grade benchmarks with confidence intervals, explainability, ablation studies, and automated LaTeX/CSV/PDF exports.

> **Note:** ELIXIR is a **simulation research platform**. Results are not validated on real clinical data and must not be used for clinical decision-making.

---

## Benchmark Results

### Evaluation protocol

| Setting | Value |
|:--------|:------|
| **Checkpoint** | `models/mortality_focus/checkpoints/adaptive_safe_ppo_250000_steps.zip` |
| **Training** | 300k mortality-focused run (best at 250k via early stopping) |
| **Episodes per policy** | 100 |
| **Max episode length** | 120 steps |
| **Seed** | 42 |
| **Safety layer** | 5-level hierarchical controller (enabled for all policies) |
| **Transformer** | Belief Transformer, `seq_len=4`, 48-dim observations |
| **Confidence intervals** | Wilson score (mortality) · bootstrap 2000 resamples (continuous) |
| **Significance tests** | Fisher exact (mortality) · Welch *t*-test (continuous) |

> Full artifacts: [`publications/PUBLICATION_RESULTS.md`](publications/PUBLICATION_RESULTS.md) · [`logs/publication_results.json`](logs/publication_results.json)

---

### Primary outcomes (with 95% CI)

| Policy | Mortality ↓ | Survival Time ↑ | Constraint Violations ↓ | Organ Damage ↓ |
|:-------|:------------|:----------------|:------------------------|:---------------|
| Random | 77.0% `[67.8, 84.2]` | 78.6 `[70.3, 85.8]` | 36.9 `[32.9, 40.4]` | 0.309 `[0.269, 0.354]` |
| Heuristic | 61.0% `[51.2, 70.0]` | 85.4 `[78.1, 92.4]` | 25.9 `[23.4, 28.4]` | 0.359 `[0.332, 0.388]` |
| Expert | 73.0% `[63.6, 80.7]` | 75.5 `[69.0, 82.4]` | 23.3 `[21.0, 25.7]` | 0.366 `[0.336, 0.394]` |
| **Adaptive Safe PPO** | **1.0% `[0.2, 5.4]`** | **118.8 `[116.4, 120.0]`** | **1.9 `[1.5, 2.4]`** | **0.212 `[0.177, 0.247]`** |

↓ = lower is better · ↑ = higher is better

---

### Full benchmark table (all 13 metrics)

Values are **mean ± interpretation** over 100 episodes. Arrow indicates preferred direction.

#### Clinical & survival

| Policy | Mortality ↓ | Survival Rate ↑ | Survival Time ↑ | Episode Length ↑ |
|:-------|------------:|----------------:|----------------:|-----------------:|
| Random | 77.0% | 23.0% | 78.6 | 78.6 |
| Heuristic | 61.0% | 39.0% | 85.4 | 85.4 |
| Expert | 73.0% | 27.0% | 75.5 | 75.5 |
| **Adaptive Safe PPO** | **1.0%** | **99.0%** | **118.8** | **118.8** |

#### Hemodynamics & metabolism

| Policy | Mean BP ↑ | MAP Recovery ↑ | Shock Recovery ↑ | Lactate Norm. ↑ |
|:-------|----------:|---------------:|-----------------:|----------------:|
| Random | 152.8 mmHg | 1.86 | 1.16 | 0.863 |
| Heuristic | 144.0 mmHg | 1.68 | 1.00 | 0.867 |
| Expert | 144.3 mmHg | 1.69 | 1.02 | 0.861 |
| **Adaptive Safe PPO** | **166.3 mmHg** | **2.13** | **1.25** | **0.943** |

#### Safety & resource use

| Policy | Constraint Violations ↓ | Safety Interventions ↓ | Organ Damage ↓ | Blood Units ↓ | Fluid (mL) ↓ |
|:-------|------------------------:|-----------------------:|---------------:|--------------:|-------------:|
| Random | 36.9 | 54.2 | 0.309 | 84.6 | 32,471 |
| Heuristic | 25.9 | 40.2 | 0.359 | 76.4 | 22,166 |
| Expert | 23.3 | 37.0 | 0.366 | 68.6 | 20,376 |
| **Adaptive Safe PPO** | **1.9** | **2.1** | **0.212** | 176.7 | 58,835 |

#### Training reward (simulator-specific)

| Policy | Total Reward |
|:-------|-------------:|
| Random | −674.0 |
| Heuristic | −1,133.2 |
| Expert | −1,051.1 |
| **Adaptive Safe PPO** | **+598.2** |

> Adaptive Safe PPO receives stronger safety shaping during training, so raw reward is not directly comparable to baselines. Prefer clinical metrics (mortality, survival time, organ damage) for evaluation.

---

### Adaptive Safe PPO vs Random — statistical significance

| Metric | Random | Ours | *p*-value | Significant |
|:-------|-------:|-----:|----------:|:-----------:|
| Mortality rate ↓ | 0.770 | 0.010 | 7.07 × 10⁻³³ | Yes |
| Survival time ↑ | 78.6 | 118.8 | 1.64 × 10⁻¹⁶ | Yes |
| Constraint violations ↓ | 36.9 | 1.9 | 1.44 × 10⁻³³ | Yes |
| Organ damage ↓ | 0.309 | 0.212 | 7.28 × 10⁻⁴ | Yes |

All primary metrics significant at *p* < 0.001.

---

### Key improvements (Adaptive Safe PPO vs best baseline)

| Metric | Best baseline | Ours | Improvement |
|:-------|:-------------:|-----:|:------------|
| Mortality ↓ | 61.0% (Heuristic) | **1.0%** | **−60.0 pp** |
| Survival time ↑ | 85.4 (Heuristic) | **118.8** | **+33.4 steps (+39%)** |
| Constraint violations ↓ | 23.3 (Expert) | **1.9** | **−21.4 (−92%)** |
| Organ damage ↓ | 0.309 (Random) | **0.212** | **−31%** |
| Lactate normalization ↑ | 0.867 (Heuristic) | **0.943** | **+8.8%** |

---

## Evaluation Metrics

Each metric is computed per episode and aggregated over the benchmark run.

| Metric | Definition | Direction |
|:-------|:-----------|:---------:|
| **Mortality rate** | Fraction of episodes ending in patient death | ↓ |
| **Survival rate** | 1 − mortality rate | ↑ |
| **Survival time** | Mean steps survived before death or horizon | ↑ |
| **Episode length** | Total steps per episode (identical to survival time here) | ↑ |
| **Mean BP** | Average blood pressure (mmHg) during episode | ↑ |
| **MAP recovery** | Normalized MAP improvement: `max(0, mean_BP − 60) / 50` | ↑ |
| **Shock recovery** | Shock index improvement: `max(0, 1.5 − mean_shock)` | ↑ |
| **Lactate normalization** | Metabolic recovery: `max(0, 1 − lactate_final / 10)` | ↑ |
| **Blood usage** | Total blood product units administered | context |
| **Fluid usage** | Total IV fluid volume (mL) administered | context |
| **Constraint violations** | Actions modified by the safety controller | ↓ |
| **Safety interventions** | Count of hierarchical safety overrides per episode | ↓ |
| **Organ damage** | Mean mortality-risk proxy (organ stress integration) | ↓ |
| **Total reward** | Cumulative simulator reward (includes safety penalties) | ↑ |

**Action space (6 discrete interventions):**

| Action | Intervention |
|:------:|:-------------|
| 0 | No treatment |
| 1 | Fluid bolus (500 mL) |
| 2 | Fluid + low-dose vasopressor |
| 3 | Blood + vasopressor + moderate FiO₂ |
| 4 | Transfusion + high vasopressor + high FiO₂ |
| 5 | Full resuscitation (fluids + blood + max FiO₂) |

**12-dim patient state:** BP · HR · SpO₂ · lactate · blood loss · GCS · urine output · organ stress · reserve · microcirculation · shock index · mortality risk

---

## Architecture

```mermaid
flowchart TB
    subgraph Simulator["Digital Twin"]
        CV[Cardiovascular]
        O2[Oxygen Transport]
        HEM[Hemorrhage]
        LAC[Lactate / Organs]
        PKPD[PK / PD]
    end

    subgraph RL["Learning Loop"]
        ENV[Safe Trauma Env]
        BT[Belief Transformer]
        NS[Neuro-Symbolic Rules]
        QVQC[PennyLane VQC Layer]
        ASPPO[Adaptive Safe PPO]
    end

    subgraph Safety["5-Level Safety"]
        L1[Validation]
        L2[Clinical]
        L3[Physiology]
        L4[Risk]
        L5[Emergency]
    end

    subgraph Output["Research Outputs"]
        BENCH[Benchmark Suite]
        PUB[Publication Reports]
        DASH[React + FastAPI Dashboard]
    end

    Simulator --> ENV
    ENV --> BT --> NS --> QVQC --> ASPPO
    Safety --> ENV
    ASPPO --> BENCH --> PUB
    ASPPO --> DASH
```

---

## Key Features

| Area | Capability |
|:-----|:-----------|
| **Physiology** | Coupled CV, O₂, hemorrhage, lactate, organ failure, PK/PD |
| **Safety** | Hierarchical 5-level controller integrated into the RL reward |
| **Algorithm** | Adaptive Safe PPO with optional Belief Transformer encoding |
| **Quantum hybrid** | Optional PennyLane VQC layer on transformer features (`use_quantum: true`) |
| **Neuro-symbolic AI** | Clinical rule engine + differentiable symbolic encoder (`use_neuro_symbolic: true`) |
| **Full hybrid** | Belief Transformer + neuro-symbolic rules + PennyLane VQC (`use_quantum` + `use_neuro_symbolic`) |
| **Baselines** | Random, heuristic, expert rule-based, PPO, DQN, SAC |
| **Evaluation** | 13+ metrics, 95% CIs, statistical significance testing |
| **Explainability** | Feature importance, policy probabilities, safety interventions |
| **Reproducibility** | YAML configs, global seeds, TensorBoard, optional W&B |
| **Publication** | CSV, LaTeX, PDF figures, JSON/Markdown reports |

---

## Setup

```bash
cd ELIXER
pip install -r requirements.txt
```

**Requirements:** Python 3.10+, PyTorch 2.0+, Gymnasium, Stable-Baselines3, PennyLane (quantum hybrid)

**Optional (dashboard):**
```bash
cd visualization/react-dashboard
npm install
```

---

## Quick Start

### Run tests

```bash
pytest tests/ -v
```

### Train Adaptive Safe PPO

```bash
# Quick validation (~5 min)
python scripts/train_and_benchmark.py --config config/quick_train.yaml

# Full mortality-focused training (300k steps)
python scripts/train_and_benchmark.py --config config/train_mortality_focus.yaml

# Resume interrupted training
python scripts/train_and_benchmark.py --config config/train_mortality_focus.yaml --resume

# Quantum-hybrid training (Belief Transformer + PennyLane VQC, 50k steps)
python scripts/train_and_benchmark.py --config config/train_quantum.yaml

# Full neuro-symbolic + quantum hybrid (50k steps)
python scripts/train_and_benchmark.py --config config/train_full_hybrid.yaml
```

### Publication benchmark

Uses the best checkpoint (250k) with 100 episodes and generates all paper-ready artifacts:

```bash
python scripts/run_publication_benchmark.py
```

**Outputs** → `publications/`
- `PUBLICATION_RESULTS.md` — human-readable summary
- `publication_table_*.csv` — spreadsheet table
- `publication_table_*.tex` — LaTeX table
- `publication_figure_*.pdf` — bar chart with error bars
- `significance_table_*.csv` — p-values

### Demo & explainability

```bash
python main.py --mode demo
python main.py --algorithm adaptive_safe_ppo --timesteps 50000
python main.py --explain
```

---

## Dashboards

### React + FastAPI (recommended)

**Terminal 1 — API** (must run from project root):

```powershell
cd c:\ELIXER\ELIXER
.\scripts\start_api.ps1
```

**Terminal 2 — React UI:**

```powershell
cd c:\ELIXER\ELIXER\visualization\react-dashboard
npm run dev
```

| Service | URL |
|:--------|:----|
| Dashboard | http://localhost:5173 |
| API docs | http://127.0.0.1:8000/docs |
| Health check | http://127.0.0.1:8000/health |

Enable **Adaptive Safe PPO** in the dashboard to load the trained mortality-focus model. Toggle **Quantum Hybrid** and/or **Neuro-Symbolic AI** to load hybrid checkpoints from `models/quantum_hybrid/` or `models/full_hybrid/`.

### Streamlit

```bash
streamlit run visualization/dashboard.py
```

---

## Project Structure

```text
ELIXER/
├── config/                  # YAML experiment configs
├── simulator/               # Digital twin physiology engine
│   ├── models/              # CV, O₂, hemorrhage, lactate, organs, PK/PD
│   ├── engine.py
│   └── scenarios.py         # 6 trauma scenarios
├── env/                     # Gymnasium trauma environment
├── rl/
│   ├── algorithms/          # Adaptive Safe PPO, Belief Transformer, quantum features
│   ├── expert/              # Rule-based clinician policy
│   └── reward.py            # Risk-aware meta-adaptive reward
├── quantum/                   # PennyLane VQC layer + hybrid model
├── symbolic/                  # Clinical knowledge base + neuro-symbolic encoder
├── safety/                  # 5-level hierarchical safety
├── explainability/          # Decision explanations
├── experiments/             # Benchmark + ablation framework
├── publication/             # Report & figure generation
├── scripts/
│   ├── train_and_benchmark.py
│   ├── run_publication_benchmark.py
│   └── start_api.ps1
├── models/
│   ├── mortality_focus/     # Best classical checkpoints (250k recommended)
│   ├── quantum_hybrid/      # Quantum-hybrid training outputs
│   └── full_hybrid/         # Neuro-symbolic + quantum hybrid outputs
├── publications/            # Generated paper artifacts
├── visualization/
│   ├── medical_api.py       # FastAPI v2.0
│   └── react-dashboard/     # React clinical UI
├── tests/                   # 28 unit & integration tests
└── docs/                    # Architecture, experiment guide, model card
```

---

## Research Contributions

1. **Adaptive Safe PPO** — Safety constraints embedded in the PPO learning loop via Lagrangian penalties and risk-aware reward shaping
2. **Hierarchical Safety Architecture** — Validation → clinical → physiology → risk → emergency override layers
3. **Coupled Physiology Engine** — Multi-subsystem digital twin with patient phenotypes and PK/PD delays
4. **Belief Transformer** — Temporal state encoding for partially observed trauma dynamics
5. **Quantum Hybrid Policy** — Variational quantum circuit (4 qubits, 3 layers) fused with transformer beliefs for non-linear feature mixing
6. **Neuro-Symbolic AI** — YAML clinical knowledge base with rule engine; differentiable symbolic encoder fused before quantum layer

### Quantum hybrid pipeline

When `use_quantum: true` in training config:

1. **Belief Transformer** encodes the last `seq_len` patient states into a belief vector
2. A linear projection maps beliefs to **4 qubit rotation angles**
3. A **PennyLane VQC** (RY/RZ encoding, RX/RY/RZ variational layers, ring CNOT entanglement) produces quantum expectation values
4. A fusion MLP feeds the quantum features into the **Adaptive Safe PPO** actor–critic heads

Config: `config/train_quantum.yaml` · Feature extractor: `rl/algorithms/quantum_features.py` · Circuit: `quantum/layer.py`

### Neuro-symbolic + full hybrid pipeline

When `use_neuro_symbolic: true`:

1. **Clinical Rule Engine** (`symbolic/clinical_knowledge.yaml`) evaluates vitals against trauma resuscitation rules
2. **NeuroSymbolicEncoder** produces differentiable rule activations, vital deviations, and action priors
3. Symbolic features are **concatenated with neural beliefs** before the quantum layer (full hybrid) or fusion MLP (neuro-symbolic only)

Full hybrid config: `config/train_full_hybrid.yaml` · Extractor: `rl/algorithms/neuro_symbolic_quantum_features.py` · Rules: `symbolic/rule_engine.py`

**Baselines:** Random, heuristic, expert, PPO, DQN, SAC  
**Extensions:** World model, curriculum learning, counterfactual evaluation, distributional RL, Bayesian mortality

---

## Trauma Scenarios & Phenotypes

**Scenarios:** mild trauma · moderate trauma · severe trauma · massive hemorrhage · septic complications · polytrauma

**Phenotype presets:** young_healthy · elderly_frail · cardiac_limited · bleeder · respiratory_compromised · renal_insufficient

Configure via `config/*.yaml` or `simulator/variability.py`.

---

## Configuration Reference

| Config | Purpose |
|:-------|:--------|
| `config/quick_train.yaml` | Fast 8k-step validation |
| `config/train_production.yaml` | Standard 200k production run |
| `config/train_mortality_focus.yaml` | Mortality-optimized 300k training |
| `config/publication_benchmark.yaml` | 100-episode publication eval |

---

## Documentation

| Document | Description |
|:---------|:------------|
| [Architecture](docs/ARCHITECTURE.md) | System design and module map |
| [Experiment Guide](docs/EXPERIMENT_GUIDE.md) | Training, benchmarks, ablations |
| [Model Card](docs/MODEL_CARD.md) | Intended use and limitations |
| [Contributing](docs/CONTRIBUTING.md) | Development standards |

---

## Limitations

- Simulator-only evaluation — no real patient validation
- Expert/heuristic baselines are algorithmic, not human clinicians
- Best checkpoint (250k) selected via early stopping; final 300k step model may regress
- Single-seed results — multi-seed runs recommended for top-tier venues

---

## Citation

```bibtex
@software{elixir2026,
  title   = {ELIXIR: Emergency Learning Intelligence for eXtended Intensive Resuscitation},
  author  = {MUKILAN0608},
  year    = {2026},
  url     = {https://github.com/MUKILAN0608/ELIXER}
}
```

---

## License

See [LICENSE](LICENSE).

---

<div align="center">

**Built for safe, reproducible trauma RL research**

*Simulator study · Not for clinical use*

</div>
