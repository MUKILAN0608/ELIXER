"""Statistical utilities for ELIXIR-P2B (spec §34).

Distinguishes episode-level uncertainty (pooled Wilson CI, Fisher exact) from
seed-level training variability (paired tests across seeds).
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np


def wilson_ci(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def seed_summary(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr)) if n else float("nan")
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci_half = 1.96 * sd / math.sqrt(n) if n > 1 else 0.0
    return {"mean": mean, "sd": sd, "ci_low": mean - ci_half, "ci_high": mean + ci_half, "n_seeds": n}


def fisher_exact_mortality(deaths_a: int, n_a: int, deaths_b: int, n_b: int) -> Dict[str, float]:
    """Two-sided Fisher exact test on 2x2 mortality table."""
    try:
        from scipy.stats import fisher_exact
        table = [[deaths_a, n_a - deaths_a], [deaths_b, n_b - deaths_b]]
        odds, p = fisher_exact(table, alternative="two-sided")
        return {"odds_ratio": float(odds), "p_value": float(p)}
    except Exception:
        return {"odds_ratio": float("nan"), "p_value": float("nan")}


def paired_t_across_seeds(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Paired comparison across seeds (a vs b)."""
    try:
        from scipy.stats import ttest_rel, wilcoxon
        a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
        if len(a) != len(b) or len(a) < 2:
            return {"p_value": float("nan"), "mean_diff": float(np.mean(a) - np.mean(b)) if len(a) and len(b) else float("nan")}
        t, p = ttest_rel(a, b)
        res = {"t_stat": float(t), "p_value": float(p), "mean_diff": float(np.mean(a - b))}
        try:
            _, pw = wilcoxon(a, b)
            res["wilcoxon_p"] = float(pw)
        except Exception:
            pass
        return res
    except Exception:
        return {"p_value": float("nan")}


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    pooled = math.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2))
    if pooled == 0:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled)
