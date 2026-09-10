# NeurIPS Main Track — Submission Roadmap

## Target

**NeurIPS 2026 Main Track** (not workshop). ELIXIR must be reframed as a **methods + benchmark** paper on **safe RL under coupled constraints**, not a clinical deployment claim.

## Core thesis (main track)

> How should safe RL be trained and evaluated when treatment resources and observation quality are jointly constrained?

This is broader than GlobalSouthAI workshop framing and aligns with NeurIPS core areas: RL, safety, robustness, reproducibility.

## What changed (this upgrade)

| Component | Workshop (before) | Main track (now) |
|:----------|:------------------|:-----------------|
| Training | Resource curriculum only | **Coupled resource + observation curriculum** |
| Model | RC-Safe-PPO | **RC-Safe-PPO++** (`models/main_track/`) |
| Benchmark | `neurips_primary` | **`neurips_main_track`** + Wilson CIs + directional stats |
| Paper | `ELIXIR_GlobalSouthAI.tex` | **`ELIXIR_NeurIPS_MainTrack.tex`** |
| Claims | Global South protocol win | **CC-MDP formulation + curriculum ablation** |

## Run pipeline (from `c:\ELIXER\ELIXER`)

### 1. Train RC-Safe-PPO++ (~40 min at 250k steps)

```bash
cd c:\ELIXER\ELIXER
python scripts/train_resource_aware.py --curriculum main_track --timesteps 250000
```

### 2. Run main-track benchmark (~10 min)

```bash
python scripts/run_main_track_benchmark.py
```

Outputs: `results/neurips_main_track_*/NEURIPS_MAIN_TRACK.md`

### 3. Regenerate research report

```bash
python scripts/generate_research_report.py
```

## Supported main-track claims (after training + benchmark)

1. **CC-MDP formulation** for coupled resource + observation constraints
2. **Resource curriculum** improves RL at R0 full obs (41.6% vs 58.0% heuristic, p < 0.001) — *canonical*
3. **Safety controller** causally reduces mortality (ablation)
4. **Open reproducible benchmark** with pre-registration and claim classification
5. **Coupled curriculum** addresses partial-obs failure — **NOT SUPPORTED** (RC-Safe-PPO++: 82.8% vs RC-Safe-PPO 41.6% at R0 full)

## Not supported (state explicitly)

1. Clinical deployment or real-patient validation
2. Universal superiority over heuristics
3. Solution to R1/R2 catastrophic scarcity
4. Quantum/hybrid superiority

## Main-track gap checklist

| Requirement | Status |
|:------------|:-------|
| Novel algorithmic contribution | Coupled curriculum + RC-Safe-PPO++ |
| Rigorous multiseed statistics | Fisher + Wilson + directional |
| Honest negative results | R1 collapse, partial-obs failure documented |
| External validation (second domain or real data) | **Blocker for strong main-track accept** |
| RC-Safe-PPO++ trained + evaluated | Done — **negative ablation** (82.8% at R0 vs 41.6% resource-only) |
| Author names + anonymous repo | Fill before submission |
| Limitations section | In paper draft |

## Realistic assessment

| Outcome | Probability without external validation |
|:--------|:----------------------------------------|
| Main track **accept** | Low–moderate (strong benchmark paper, weak if partial-obs still fails) |
| Main track **revise & resubmit** | Possible if coupled curriculum fixes R0_partial |
| Workshop accept | High (current numbers) |

**To maximize main-track odds:** (1) run coupled-curriculum training, (2) show R0_partial improvement, (3) add a second environment or published dataset comparison, (4) compare to CPO/Lagrangian safe RL baselines.

## Paper files

- Main track: [`paper/ELIXIR_NeurIPS_MainTrack.tex`](../paper/ELIXIR_NeurIPS_MainTrack.tex)
- Workshop (backup): [`paper/ELIXIR_GlobalSouthAI.tex`](../paper/ELIXIR_GlobalSouthAI.tex)
