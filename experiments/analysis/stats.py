"""Statistical helpers for NeurIPS main-track evaluation."""

from __future__ import annotations

import math
from typing import Dict, Tuple


def wilson_ci(deaths: int, total: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Wilson score interval for binomial proportion (mortality rate)."""
    if total <= 0:
        return (float("nan"), float("nan"))
    p = deaths / total
    z = 1.959963984540054 if alpha <= 0.05 else 1.0
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def fisher_test_with_direction(
    deaths_a: int,
    total_a: int,
    deaths_b: int,
    total_b: int,
) -> Dict[str, float | bool | str]:
    """
    Fisher exact test comparing mortality of model A vs model B.

    Δ mortality = heuristic (B) - model (A); positive Δ => model better.
    """
    from scipy import stats

    surv_a = total_a - deaths_a
    surv_b = total_b - deaths_b
    table = [[deaths_a, surv_a], [deaths_b, surv_b]]
    _, p_val = stats.fisher_exact(table)
    rate_a = deaths_a / max(total_a, 1)
    rate_b = deaths_b / max(total_b, 1)
    a_better = rate_a < rate_b
    return {
        "p_value": float(p_val),
        "p_value_formatted": format_p_value(float(p_val)),
        "significant_005": float(p_val) < 0.05,
        "a_mortality": rate_a,
        "b_mortality": rate_b,
        "a_better_than_b": a_better,
        "effect_pp": (rate_b - rate_a) * 100.0,
    }


def format_p_value(p: float) -> str:
    """NeurIPS-style p-value formatting (never report p=0.0000)."""
    if p < 0.001:
        return "p < 0.001"
    if p < 0.01:
        return f"p = {p:.3f}"
    return f"p = {p:.4f}"


def seed_aggregate(mortality_rates: list) -> Dict[str, float]:
    """Across-seed mean ± SD (complement to pooled Wilson CI)."""
    if not mortality_rates:
        return {"mean": float("nan"), "std": float("nan"), "n_seeds": 0}
    import numpy as np
    arr = np.asarray(mortality_rates, dtype=float)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "n_seeds": len(arr),
    }
