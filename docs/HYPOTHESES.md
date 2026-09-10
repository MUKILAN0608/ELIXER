# Research Hypotheses (Pre-registered)

> Protocol: [`config/protocols/main_track.yaml`](../config/protocols/main_track.yaml)  
> Status updated from canonical results — [`CLAIM_AUDIT.md`](CLAIM_AUDIT.md)

| ID | Hypothesis | Result |
|:---|:-----------|:-------|
| **H1** | RC-Safe-PPO improves simulated mortality vs conventional baselines under full-resource, full-observation conditions | **SUPPORTED** — 41.6% vs 58.0% heuristic (p < 0.001) |
| **H2** | RC-Safe-PPO maintains its advantage under resource scarcity | **NOT SUPPORTED** — 100% mortality at R1 for all models |
| **H3** | RC-Safe-PPO remains robust under partial observability | **NOT SUPPORTED** — 84.8% vs 77.6% heuristic at R0 partial |
| **H4** | Resource-aware training improves robustness vs full-resource-only training | **PARTIALLY SUPPORTED** — wins at R0 full; fails at R1/R0 partial |
| **H5** | The safety controller reduces unsafe actions independently of the learned policy | **SUPPORTED** — ablation A (100%) vs D (62%) |
| **H6** | Belief-based temporal modeling improves robustness to observation masking | **NOT SUPPORTED** — coupled curriculum (RC++) regressed |
| **H7** | Resource-aware training produces smoother degradation as resources decrease | **NOT SUPPORTED** — catastrophic collapse at R1 (60% budget) |
| **H8** | The model generalizes to unseen phenotypes and scenarios | **PARTIALLY SUPPORTED** — see distribution_shift / cross_scenario studies |
| **H9** | Quantum/hybrid architectural complexity improves performance | **NOT SUPPORTED** — classical 58% vs full hybrid 88% |

## Central research question

> How robustly can safety-constrained reinforcement learning support emergency
> decision-making when physiological observations and treatment resources become
> increasingly constrained?

## Notes

- H9 is explicitly empirical; negative result is valid science.
- Hypotheses are tested under **simulation only** — no clinical claims.
- Regenerate claim status: `python publication/generate_results.py`
