# ELIXIR

**Emergency Learning Intelligence for eXtended Intensive Resuscitation**  
Digital Twin + Safe Reinforcement Learning for trauma-care decision support.

---

## Vision

ELIXIR simulates a critically injured patient as a digital twin and trains an RL policy to optimize stabilization actions (fluids, vasopressors, transfusion, oxygen strategy) under safety constraints.

This repository combines:
- a multi-organ physiology simulator,
- a Gymnasium-compatible trauma environment,
- advanced and practical RL stacks,
- a safety controller for risk-aware action handling,
- and a Streamlit live training dashboard with checkpoint reuse.

---

## Core Features

### 1) High-fidelity trauma digital twin
- Cardiovascular, oxygenation, metabolic shock, and organ-stress dynamics
- Delayed treatment effects via pharmacokinetic buffers
- Derived clinical signals (shock index, mortality risk)
- Episode termination on severe decompensation or horizon limit

### 2) Patient variability engine
- Randomized phenotype generation (age, trauma severity, vascular profile, drug sensitivity)
- Heterogeneous trajectories for robust policy behavior

### 3) Safe RL environment
- Gymnasium `Env` interface for interoperability
- Discrete action space mapped to clinically meaningful interventions
- Rich observation vector (hemodynamics, perfusion, reserve, risk)
- Risk-aware reward shaping

### 4) Multi-layer safety control
- Hard action clamping
- Rate limiting across time
- Physiological guardrails
- Catastrophic instability detection and penalties

### 5) RL agent support
- Practical dashboard/training flow with PPO-compatible agent factory
- Research modules for Transformer belief modeling, distributional value learning, Bayesian uncertainty, and meta features

### 6) Live Streamlit training dashboard
- Real-time vitals charts + training metrics
- Episode-level learning loop
- Per-episode checkpointing
- **Reuse-only mode**: loads `model_latest.zip` and continues from saved policy

---

## Novelty Highlights

ELIXIR is designed around the following novel integration points:

1. **Digital Twin + Safe RL Co-Design**  
  Safety is not bolted on after training; guardrails and risk logic are active in the control loop.

2. **Clinically-structured Action Abstraction**  
  Discrete RL decisions are mapped to intervention bundles reflecting real trauma stabilization levers.

3. **Risk-augmented Optimization Target**  
  Reward combines stabilization quality, organ stress, and mortality-linked penalties for safer behavior shaping.

4. **Checkpoint-aware Interactive Training**  
  Dashboard-driven experimentation with episode-wise persistence and immediate policy reuse.

5. **Research-Ready Hybrid Extensions**  
  Quantum/hybrid and advanced Transformer/distributional modules are included as an extensible path for next-stage experiments.

---

## Project Layout

```text
ELIXIR/
├── config/
│   └── settings.py
├── simulator/
│   ├── digital_twin.py
│   ├── physiology.py
│   └── variability.py
├── env/
│   └── trauma_env.py
├── rl/
│   ├── agent.py
│   ├── reward.py
│   └── train.py
├── quantum/
│   ├── quantum_policy.py
│   └── hybrid_model.py
├── safety/
│   ├── risk_controller.py
│   └── constraints.py
├── utils/
│   ├── logger.py
│   └── metrics.py
├── visualization/
│   └── dashboard.py
├── main.py
├── requirements.txt
└── README.md
```

---

## Setup

```bash
pip install -r requirements.txt
```

Python 3.10+ recommended.

---

## Run Modes

### A) Main training/evaluation pipeline

```bash
python main.py
```

Runs policy training flow and evaluation episodes with logging.

### B) Live training dashboard (Streamlit)

From project root:

```bash
streamlit run visualization/dashboard.py
```

Or from `visualization/`:

```bash
streamlit run dashboard.py
```

### C) Professional medical dashboard (React + Recharts)

1) Start the ELIXIR medical API backend (FastAPI):

```bash
uvicorn visualization.medical_api:app --host 127.0.0.1 --port 8000 --reload
```

2) Start the React frontend:

```bash
cd visualization/react-dashboard
npm install
npm run dev
```

Then open `http://localhost:5173`.

Professional dashboard features include:
- Clinical KPI cards (BP, HR, SpO2, lactate, shock, mortality, perfusion)
- Vital trend charts, risk envelope chart, metabolic/perfusion chart
- Reward trend and survival steps per episode
- Session controls (start, step, auto-run, stop, reset)
- Checkpoint status panel with reuse-only loading behavior
- Live WebSocket stream (`/ws/session`) for smooth real-time updates

---

## Checkpointing & Reuse

Dashboard training stores checkpoints in:

`models/live_checkpoints/`

Generated artifacts:
- `model_episode_<N>.zip`
- `model_latest.zip`

Current dashboard behavior is **reuse-only**:
- It expects `model_latest.zip` to exist
- It loads the latest policy and continues learning
- If missing, dashboard blocks start and prompts for checkpoint creation

---

## Experimental Modules

The repository includes experimental modules for:
- Transformer-based belief encoding
- Distributional RL value estimation
- Bayesian mortality uncertainty heads
- Hybrid quantum policy/value models

These are provided for research extension and are not all wired into the default dashboard route.

---

## Metrics Tracked

- Episode reward trajectory
- Survival steps per episode
- Blood pressure trend
- Oxygen saturation trend
- Shock index trend
- Mortality risk trend

---

## Reproducibility Notes

- Keep dependency versions pinned via `requirements.txt`
- Use fixed seeds (where applicable) for controlled comparisons
- Compare policies against same patient variability distributions

---

## Roadmap (Suggested)

- Offline pretraining from scripted clinical policies
- Multi-agent ICU bed simulation
- Counterfactual safety auditing
- Calibrated uncertainty for intervention confidence
- Evaluation suite against synthetic clinical benchmarks

---

## Citation

```bibtex
@software{elixir2026,
  title={ELIXIR: Digital Twin Reinforcement Learning for Trauma Care},
  author={MUKILAN0608},
  year={2026},
  url={https://github.com/MUKILAN0608/ELIXER}
}
```

---

## License

See [LICENSE](LICENSE).