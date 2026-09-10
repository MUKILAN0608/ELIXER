# ELIXIR Model Card

## Model Overview

| Field | Value |
|-------|-------|
| **Name** | ELIXIR (Emergency Learning Intelligence for eXtended Intensive Resuscitation) |
| **Type** | Safe Reinforcement Learning + Digital Twin |
| **Primary Algorithm** | Adaptive Safe PPO (original contribution) |
| **Baselines** | PPO, DQN, SAC, Random, Rule-based, Expert |
| **Environment** | Gymnasium `TraumaEnv` (12-dim obs, 6 discrete actions) |
| **Horizon** | 120 steps (minutes) |

## Intended Use

- Research on safe RL for trauma resuscitation decision support
- Benchmarking RL algorithms against clinical rule-based policies
- Ablation studies on safety, reward, and model components
- **Not intended** for direct clinical deployment without validation

## Training Data

- Synthetic digital twin trajectories (no real patient data)
- Expert demonstrations from rule-based clinician policy
- Self-generated online RL experience

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| Mortality rate | Fraction of episodes ending in death |
| Survival time | Steps survived before termination |
| MAP recovery | Mean arterial pressure normalization |
| Shock recovery | Shock index reduction |
| Lactate normalization | Metabolic recovery proxy |
| Blood/fluid usage | Resource utilization |
| Constraint violations | Safety override frequency |
| Safety interventions | Hierarchical safety activations |

## Limitations

- Simplified physiology (not FDA-grade simulation)
- No real-world clinical validation
- Discrete action abstraction (not continuous dosing)
- Per-episode resource budgets are simulation stress-test levels, not clinical thresholds
- Mortality risk in observation space is a simulator proxy — use observation ablation for robustness claims
- Single-seed headline results require multi-seed confirmation (`config/experiments/multiseed.yaml`)

## Ethical Considerations

- Decision support only; does not replace clinician judgment
- Safety architecture designed to prevent harmful action sequences
- Transparent explainability for every intervention decision

## Citation

```bibtex
@software{elixir2026,
  title={ELIXIR: Emergency Learning Intelligence for eXtended Intensive Resuscitation},
  author={ELIXIR Research Team},
  year={2026},
  url={https://github.com/elixir-research/elixir}
}
```
