# Resource Degradation Curve

> Mortality vs resource budget (full observation). Lower is better.

| Resource | Heuristic | PPO | Safe PPO | RC-Safe-PPO |
|:---------|----------:|----:|---------:|------------:|
| 100% | 62.0% | 40.0% | 66.5% | 42.5% |
| 80% | 86.0% | 45.5% | 100.0% | 86.5% |
| 60% | 100.0% | 48.0% | 100.0% | 100.0% |
| 40% | 100.0% | 53.5% | 100.0% | 100.0% |
| 30% | 100.0% | 52.0% | 100.0% | 100.0% |

**Key finding:** All policies collapse toward 100% mortality under severe scarcity (30–40%).
RC-Safe-PPO advantage at R0 does not persist. See `publication/figures/resource_degradation_curve.png`.