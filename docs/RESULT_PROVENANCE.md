# Result Provenance

## 41.6% vs 82.8% discrepancy — RESOLVED

Different models, **same canonical evaluation protocol** (`config/protocols/main_track.yaml`).

| Model | R0_full mortality | Checkpoint | Training |
|:------|------------------:|:-----------|:---------|
| RC-Safe-PPO | 41.6% | `models/resource_aware_mixed/adaptive_safe_ppo.zip` | Mixed resource curriculum |
| RC-Safe-PPO++ | 82.8% | `models/main_track/adaptive_safe_ppo.zip` | Coupled resource + obs curriculum |

**Root cause:** Coupled observation stress during training regressed R0 full-obs
performance. Documented as a **negative ablation**, not an evaluation bug.

**Checkpoint hashes:**
- `models/mortality_focus/checkpoints/adaptive_safe_ppo_250000_steps.zip` → `3da8ccecf09e4558`
- `models/resource_aware_mixed/adaptive_safe_ppo.zip` → `788d10c160066dbe`
- `models/main_track/adaptive_safe_ppo.zip` → `33692ee3348fda02`

## Canonical data sources

- `results/canonical_results.csv`
- `results/experiment_registry.json`
- `config/protocols/main_track.yaml`

Regenerate: `python publication/generate_results.py`