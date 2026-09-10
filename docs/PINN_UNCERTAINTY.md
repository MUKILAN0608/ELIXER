# PINN Uncertainty

## Method

**Monte Carlo dropout** on the residual network (`pinn/uncertainty.py`).

- Dropout enabled during T forward passes (default T=10)
- Per-dimension variance across samples
- Scalar uncertainty = mean variance across state dims

## Outputs

For action a at state s:

- Predicted next state ŝ_{t+1}
- Per-dim variance U_{t+1}
- Aggregate u = mean(U)

## Calibration

Neural variance is **not assumed calibrated**. Evaluate via `calibration_metrics()`:

- Correlation between predicted variance and squared error
- Coverage-style heuristic on high-variance bins

Report **U_cal** in PINN metrics; do not over-claim probabilistic calibration.

## Uncertainty-aware safety

`UncertaintyShield` computes:

```
Risk(a) = predicted_mortality_risk(s, a) + λ_u · u(a)
```

Actions above `high_risk_threshold` are replaced with conservative fallbacks (fluids / low-intensity).

## Tuning policy

Thresholds (`uncertainty_threshold`, `max_uncertainty`) are set from validation holdout — **not** test-set tuned (detail.tex Phase 8).

## Config

See `config/elixir_pinn/pinn_uncertainty.yaml` for MC sample count and threshold metadata.
