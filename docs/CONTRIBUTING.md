# Contributing to ELIXIR

Thank you for contributing to ELIXIR. This project follows research-grade software engineering practices.

## Development Setup

```bash
git clone <repo-url> ELIXER
cd ELIXER/ELIXER    # folder that contains main.py and requirements.txt
pip install -r requirements.txt
pytest tests/ -q
```

Project README: [`../README.md`](../README.md) · Documentation index: [`README.md`](README.md).

## Code Standards

- Type hints on all public functions
- Dataclasses for configuration and data structures
- Backward-compatible API changes only
- Every major component must have unit tests
- Config-driven design (no hardcoded experiment parameters)

## Architecture Principles

1. **Original vs Baseline**: Register new algorithms in `rl/research/registry.py`
2. **Safety First**: Safety must integrate into the learning loop, not just filter actions
3. **Reproducibility**: All experiments must accept a seed and log config snapshots
4. **Modularity**: Each physiological subsystem is independently testable

## Adding a New Algorithm

1. Implement in `rl/algorithms/` or `rl/research/`
2. Register in `rl/research/registry.py` with category (`baseline`, `original_contribution`, `research_extension`)
3. Add to benchmark suite in `experiments/benchmark.py`
4. Add ablation flag in `config/default_experiment.yaml`
5. Write tests in `tests/`

## Pull Request Checklist

- [ ] Tests pass (`pytest tests/ -v`)
- [ ] Backward compatibility preserved
- [ ] Configurable via YAML/JSON
- [ ] Documentation updated if API changed
- [ ] Research registry updated if new algorithm
