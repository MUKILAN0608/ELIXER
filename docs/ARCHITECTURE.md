# ELIXIR Architecture

## System Overview

```mermaid
flowchart TB
    subgraph DigitalTwin["Digital Twin (Phase 1)"]
        VAR[Patient Variability Engine]
        SCN[Trauma Scenarios]
        ENG[PhysiologyEngine]
        CV[Cardiovascular]
        OXY[Oxygen Transport]
        HEM[Hemorrhage]
        LAC[Lactate Metabolism]
        ORG[Organ Failure]
        PK[Pharmacokinetics]
        PD[Pharmacodynamics]
        VAR --> ENG
        SCN --> ENG
        ENG --> CV & OXY & HEM & LAC & ORG
        PK --> PD --> ENG
    end

    subgraph RL["Safe RL (Phases 2-4)"]
        ENV[TraumaEnv]
        ASPPO[Adaptive Safe PPO]
        EXP[Expert Policy]
        BC[Behavior Cloning]
        HYB[Hybrid Trainer]
        ENV --> ASPPO
        EXP --> BC --> HYB
    end

    subgraph Safety["Hierarchical Safety (Phase 2)"]
        L1[L1: Action Validation]
        L2[L2: Clinical Constraints]
        L3[L3: Physiology Guardrails]
        L4[L4: Risk Prediction]
        L5[L5: Emergency Override]
        L1 --> L2 --> L3 --> L4 --> L5
    end

    subgraph Research["Research Modules (Phase 3)"]
        REG[Research Registry]
        CUR[Curriculum]
        WM[World Model]
        CF[Counterfactual]
        TR[Belief Transformer]
        DIST[Distributional RL]
        BAY[Bayesian Mortality]
    end

    subgraph Experiments["Experimental Framework (Phases 6-8)"]
        BENCH[Benchmark Suite]
        ABL[Ablation Studies]
        REP[Publication Reporter]
        TRACK[Experiment Tracker]
    end

    DigitalTwin --> ENV
    Safety --> ENV
    ENV --> ASPPO
    ASPPO --> BENCH
    Research --> ASPPO
    BENCH --> REP
    ABL --> REP
```

## Module Classification

### Original ELIXIR Contributions
- Adaptive Safe PPO (safety-integrated learning loop)
- Hierarchical 5-level safety architecture
- Coupled multi-subsystem physiology engine
- Risk-aware meta-adaptive reward shaping

### Baselines
- PPO, DQN, SAC (via Stable-Baselines3)
- Random and rule-based policies
- Expert clinician policy

### Research Extensions
- Belief Transformer temporal encoding
- Distributional (quantile) value learning
- Bayesian mortality uncertainty
- World model planning
- Counterfactual evaluation
- Curriculum learning
- Quantum hybrid policy

## Directory Structure

```
ELIXER/
├── config/           # Settings + experiment YAML/JSON
├── simulator/
│   ├── models/       # Coupled physiological subsystems
│   ├── engine.py     # PhysiologyEngine orchestrator
│   ├── scenarios.py  # Trauma scenario definitions
│   └── ...
├── safety/
│   ├── hierarchical.py  # 5-level safety (NEW)
│   └── ...
├── rl/
│   ├── algorithms/   # Adaptive Safe PPO (NEW)
│   ├── expert/       # Expert policy (NEW)
│   ├── offline/      # BC + hybrid (NEW)
│   └── research/     # Extensions registry (NEW)
├── explainability/   # Decision explanations (NEW)
├── experiments/      # Benchmark + ablation (NEW)
├── reproducibility/  # Seeds, tracking, replay (NEW)
├── publication/      # LaTeX, figures, reports (NEW)
└── tests/            # Unit + integration tests (NEW)
```
