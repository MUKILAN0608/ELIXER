# Reproducibility Guide

## Required Metadata

Every experiment run via `experiments/run_experiment.py` records:

- Git commit hash
- Python / PyTorch version
- Full config snapshot (`config.json`)
- Seed, episodes, checkpoint path
- Timestamp

## Standard Seeds (Multi-Seed Studies)

```text
42, 123, 2026, 3407, 7777
```

Report **mean ± std** and 95% CI. Do not select best seed.

## Checkpoint Selection Protocol

1. Define target training steps **before** training
2. Save checkpoints at fixed intervals (`checkpoint_freq` in YAML)
3. Evaluate pre-specified checkpoint — do not tune on benchmark results
4. Document checkpoint path in experiment config

## Canonical Results Pipeline

All paper and README numbers must come from measured results:

```bash
python publication/generate_results.py
```

Outputs: `results/canonical_results.csv`, `results/experiment_registry.json`,
`publication/tables/`, `docs/CLAIM_AUDIT.md`, `docs/RESULT_PROVENANCE.md`.

Protocol definition: `config/protocols/main_track.yaml`

## Commands

```bash
# Collect metadata snapshot
python scripts/collect_experiment_metadata.py --config config/experiments/baseline.yaml

# Run reproducible study
python experiments/run_experiment.py --config config/experiments/multiseed.yaml --benchmark-only

# Unit tests (run before expensive experiments)
pytest tests/ -v
```

## Output Structure

```text
results/
  <experiment_name>_<timestamp>/
    config.json
    metadata.json
    summary.json
    confidence_intervals.json
    metrics.csv
    logs/
    figures/
    tables/
```

## Dependency Pinning

Record versions from `requirements.txt`. For publication, append:

```bash
pip freeze > results/<run>/requirements_freeze.txt
```

## Hardware

Document CPU/GPU and wall-clock time in experiment notes. Quantum hybrid experiments report additional inference overhead via component ablation.

## What Is Simulation-Only

- All metrics are simulator outputs
- No real patient data
- No clinical deployment validation
