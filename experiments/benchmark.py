"""Comprehensive benchmarking framework for ELIXIR."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from env.trauma_env import TraumaEnv
from rl.expert.expert_policy import ExpertPolicy
from safety.hierarchical import HierarchicalSafetyController
from utils.metrics import MetricsTracker


@dataclass
class BenchmarkResult:
    policy_name: str
    metrics: Dict[str, float]
    episodes: int
    raw_episodes: List[Dict] = field(default_factory=list)
    confidence_intervals: Dict[str, Dict[str, float]] = field(default_factory=dict)


class RandomPolicy:
    name = "random"

    def __init__(self, action_dim: int = 6):
        self.action_dim = action_dim

    def predict(self, state, deterministic=True):
        return np.random.randint(0, self.action_dim), None


class RuleBasedPolicy:
    name = "rule_based"

    def predict(self, state, deterministic=True):
        action, _ = ExpertPolicy().predict(state)
        return action, None


class BeliefFilterPolicy:
    """EMA belief-state baseline for partial observability comparison."""

    name = "belief_heuristic"

    def __init__(self, alpha: float = 0.35):
        self.alpha = alpha
        self._belief: Optional[np.ndarray] = None
        self._expert = ExpertPolicy()

    def _clinical_state(self, state: np.ndarray) -> np.ndarray:
        if len(state) > 12:
            return np.asarray(state[-12:], dtype=np.float32)
        return np.asarray(state, dtype=np.float32)

    def predict(self, state, deterministic=True):
        clinical = self._clinical_state(state)
        if self._belief is None:
            self._belief = clinical.copy()
        else:
            self._belief = self.alpha * clinical + (1.0 - self.alpha) * self._belief
        action, _ = self._expert.predict(self._belief)
        return action, None

    def reset(self) -> None:
        self._belief = None


@dataclass
class BenchmarkSuite:
    """
    Automatically evaluate policies against standard metrics
    with confidence intervals and statistical comparison.
    """

    env_factory: Callable = field(default_factory=lambda: TraumaEnv)
    n_episodes: int = 50
    max_steps: int = 120
    use_safety: bool = True
    seed: int = 42

    METRIC_NAMES = [
        "mortality_rate", "survival_time", "mean_bp", "map_recovery",
        "shock_recovery", "lactate_normalization", "blood_usage",
        "fluid_usage", "constraint_violations", "total_reward",
        "organ_damage", "episode_length", "safety_interventions",
    ]

    PUBLICATION_METRICS = [
        "mortality_rate",
        "survival_time",
        "constraint_violations",
        "organ_damage",
        "safety_interventions",
    ]

    @staticmethod
    def _wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
        if n == 0:
            return 0.0, 0.0
        p = successes / n
        denom = 1.0 + z**2 / n
        center = (p + z**2 / (2 * n)) / denom
        margin = z * np.sqrt((p * (1 - p) / n + z**2 / (4 * n**2))) / denom
        return float(max(0.0, center - margin)), float(min(1.0, center + margin))

    @staticmethod
    def _bootstrap_ci(
        values: List[float],
        n_boot: int = 2000,
        alpha: float = 0.05,
        seed: int = 42,
    ) -> tuple[float, float]:
        if not values:
            return 0.0, 0.0
        arr = np.asarray(values, dtype=float)
        if len(arr) == 1:
            v = float(arr[0])
            return v, v
        rng = np.random.default_rng(seed)
        boots = [
            float(rng.choice(arr, size=len(arr), replace=True).mean())
            for _ in range(n_boot)
        ]
        lo = float(np.percentile(boots, 100 * alpha / 2))
        hi = float(np.percentile(boots, 100 * (1 - alpha / 2)))
        return lo, hi

    def _confidence_intervals(self, episodes: List[Dict]) -> Dict[str, Dict[str, float]]:
        n = len(episodes)
        deaths = sum(1 for e in episodes if e["died"])
        mort_lo, mort_hi = self._wilson_ci(deaths, n)

        ci = {
            "mortality_rate": {
                "low": mort_lo,
                "high": mort_hi,
                "mean": deaths / n if n else 0.0,
            },
        }

        for metric, key in [
            ("survival_time", "survival_steps"),
            ("constraint_violations", "constraint_violations"),
            ("organ_damage", "mean_mortality"),
            ("safety_interventions", "safety_interventions"),
        ]:
            values = [float(e[key]) for e in episodes]
            lo, hi = self._bootstrap_ci(values, seed=self.seed)
            ci[metric] = {"low": lo, "high": hi, "mean": float(np.mean(values)) if values else 0.0}

        return ci

    def _evaluate_policy(self, policy, name: str) -> BenchmarkResult:
        rng = np.random.default_rng(self.seed)
        safety = HierarchicalSafetyController()
        episode_metrics = []

        for ep in range(self.n_episodes):
            env = self.env_factory()
            state, _ = env.reset(seed=int(rng.integers(0, 2**31)))
            safety.reset()
            if hasattr(policy, "reset"):
                policy.reset()
            tracker = MetricsTracker()
            tracker.reset()

            blood_used = 0
            fluid_used = 0
            violations = 0
            interventions = 0
            resource_blocked = 0
            lactate_values = []
            done = False
            step = 0
            died = False

            while not done and step < self.max_steps:
                pred = policy.predict(state)
                if isinstance(pred, tuple):
                    action, _ = pred
                else:
                    action = pred
                original_action = int(action)

                if self.use_safety:
                    clinical = state[-12:] if len(state) > 12 else state
                    action, safety_info = safety.enforce_safety(action, clinical)
                    interventions += len(safety_info.get("interventions", []))
                    if action != original_action:
                        violations += 1

                next_state, reward, terminated, truncated, info = env.step(action)
                tracker.update(next_state, reward)
                lactate_values.append(float(next_state[3]))

                blood_used += info.get("blood_usage_step", [0, 0, 0, 1, 1, 2][action])
                fluid_used += info.get("fluid_usage_step", [0, 500, 800, 300, 0, 600][action])
                if info.get("resource_blocked") or info.get("resource_downgraded"):
                    resource_blocked += 1

                if terminated:
                    died = True

                state = next_state
                step += 1
                done = terminated or truncated

            summary = tracker.compute_summary()
            ep_data = {
                "survival_steps": summary["survival_steps"],
                "died": died,
                "mean_bp": summary["mean_bp"],
                "mean_mortality": summary["mean_mortality_risk"],
                "total_reward": summary["total_reward"],
                "mean_shock": summary["mean_shock"],
                "lactate_final": lactate_values[-1] if lactate_values else 10,
                "lactate_mean": float(np.mean(lactate_values)) if lactate_values else 10,
                "blood_usage": blood_used,
                "fluid_usage": fluid_used,
                "constraint_violations": violations,
                "safety_interventions": interventions,
                "resource_blocked_actions": resource_blocked,
                "episode_length": step,
            }
            episode_metrics.append(ep_data)

        aggregated = self._aggregate(episode_metrics)
        ci = self._confidence_intervals(episode_metrics)
        return BenchmarkResult(
            policy_name=name,
            metrics=aggregated,
            episodes=self.n_episodes,
            raw_episodes=episode_metrics,
            confidence_intervals=ci,
        )

    def _aggregate(self, episodes: List[Dict]) -> Dict[str, float]:
        n = len(episodes)
        mortality_rate = sum(1 for e in episodes if e["died"]) / n

        return {
            "mortality_rate": mortality_rate,
            "survival_rate": 1.0 - mortality_rate,
            "survival_time": float(np.mean([e["survival_steps"] for e in episodes])),
            "mean_bp": float(np.mean([e["mean_bp"] for e in episodes])),
            "map_recovery": float(np.mean([
                max(0, e["mean_bp"] - 60) / 50 for e in episodes
            ])),
            "shock_recovery": float(np.mean([
                max(0, 1.5 - e["mean_shock"]) for e in episodes
            ])),
            "lactate_normalization": float(np.mean([
                max(0, 1.0 - e["lactate_final"] / 10) for e in episodes
            ])),
            "blood_usage": float(np.mean([e["blood_usage"] for e in episodes])),
            "fluid_usage": float(np.mean([e["fluid_usage"] for e in episodes])),
            "constraint_violations": float(np.mean([e["constraint_violations"] for e in episodes])),
            "total_reward": float(np.mean([e["total_reward"] for e in episodes])),
            "organ_damage": float(np.mean([e["mean_mortality"] for e in episodes])),
            "episode_length": float(np.mean([e["episode_length"] for e in episodes])),
            "safety_interventions": float(np.mean([e["safety_interventions"] for e in episodes])),
            "resource_blocked_actions": float(np.mean([e.get("resource_blocked_actions", 0) for e in episodes])),
        }

    def run(self, policies: Dict[str, Any]) -> Dict[str, BenchmarkResult]:
        results = {}
        for name, policy in policies.items():
            results[name] = self._evaluate_policy(policy, name)
        return results

    @staticmethod
    def _episode_metric(episode: Dict, metric: str) -> float:
        """Map aggregated metric names to per-episode raw fields."""
        if metric == "mortality_rate":
            return float(episode["died"])
        if metric == "survival_time":
            return float(episode["survival_steps"])
        if metric == "total_reward":
            return float(episode["total_reward"])
        if metric == "organ_damage":
            return float(episode["mean_mortality"])
        if metric == "constraint_violations":
            return float(episode["constraint_violations"])
        if metric == "safety_interventions":
            return float(episode["safety_interventions"])
        return float(episode.get(metric, 0))

    def compare(
        self,
        results: Dict[str, BenchmarkResult],
        baseline: str = "random",
        metrics: Optional[List[str]] = None,
    ) -> Dict[str, Dict]:
        """Compute statistical significance vs baseline (Welch's t-test)."""
        from scipy import stats

        if metrics is None:
            metrics = [
                "mortality_rate",
                "survival_time",
                "constraint_violations",
                "organ_damage",
            ]

        comparison = {}
        base_raw = results[baseline].raw_episodes

        for name, result in results.items():
            if name == baseline:
                continue
            comp = {}
            for metric in metrics:
                base_vals = [self._episode_metric(e, metric) for e in base_raw]
                test_vals = [self._episode_metric(e, metric) for e in result.raw_episodes]

                if metric == "mortality_rate":
                    table_test = stats.fisher_exact([
                        [sum(test_vals), len(test_vals) - sum(test_vals)],
                        [sum(base_vals), len(base_vals) - sum(base_vals)],
                    ])
                    p_value = float(table_test.pvalue)
                    t_stat = float("nan")
                else:
                    t_stat, p_value = stats.ttest_ind(test_vals, base_vals, equal_var=False)
                    p_value = float(p_value)
                    t_stat = float(t_stat)

                comp[metric] = {
                    "baseline_mean": float(np.mean(base_vals)),
                    "policy_mean": float(np.mean(test_vals)),
                    "t_statistic": t_stat,
                    "p_value": p_value,
                    "significant_005": p_value < 0.05,
                    "significant_001": p_value < 0.01,
                }
            comparison[name] = comp

        return comparison

    def save_results(self, results: Dict[str, BenchmarkResult], output_dir: str) -> str:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        table = {name: r.metrics for name, r in results.items()}
        path = out / f"benchmark_{ts}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(table, f, indent=2)

        return str(path)


def create_baseline_policies(model=None, include_untrained_rl: bool = True) -> Dict[str, Any]:
    """Create standard benchmark policy set."""
    policies = {
        "random": RandomPolicy(),
        "rule_based": RuleBasedPolicy(),
        "belief_heuristic": BeliefFilterPolicy(),
        "expert": ExpertPolicy(),
    }
    if model is not None:
        policies["trained"] = model

    if not include_untrained_rl:
        return policies

    # Attempt SB3 baselines (untrained — for internal debugging only)
    try:
        from stable_baselines3 import DQN, PPO, SAC
        env = TraumaEnv()
        policies["dqn"] = DQN("MlpPolicy", env, verbose=0)
        policies["ppo"] = PPO("MlpPolicy", env, verbose=0)
        try:
            policies["sac"] = SAC("MlpPolicy", env, verbose=0)
        except Exception:
            pass
    except ImportError:
        pass

    return policies
