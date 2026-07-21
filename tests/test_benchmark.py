"""Tests for benchmark statistical comparison."""

import numpy as np

from experiments.benchmark import BenchmarkResult, BenchmarkSuite


def test_compare_uses_correct_episode_fields():
    suite = BenchmarkSuite()
    base_episodes = [
        {"died": True, "survival_steps": 50, "total_reward": -100.0,
         "mean_mortality": 0.5, "constraint_violations": 5, "safety_interventions": 2},
        {"died": False, "survival_steps": 90, "total_reward": -200.0,
         "mean_mortality": 0.3, "constraint_violations": 3, "safety_interventions": 1},
    ]
    policy_episodes = [
        {"died": False, "survival_steps": 100, "total_reward": -50.0,
         "mean_mortality": 0.2, "constraint_violations": 1, "safety_interventions": 0},
        {"died": False, "survival_steps": 110, "total_reward": -60.0,
         "mean_mortality": 0.1, "constraint_violations": 0, "safety_interventions": 0},
    ]
    results = {
        "random": BenchmarkResult("random", {}, 2, raw_episodes=base_episodes),
        "trained": BenchmarkResult("trained", {}, 2, raw_episodes=policy_episodes),
    }

    comparison = suite.compare(results, baseline="random")

    assert comparison["trained"]["survival_time"]["baseline_mean"] == 70.0
    assert comparison["trained"]["survival_time"]["policy_mean"] == 105.0
    assert comparison["trained"]["mortality_rate"]["baseline_mean"] == 0.5
    assert comparison["trained"]["mortality_rate"]["policy_mean"] == 0.0
    assert comparison["trained"]["constraint_violations"]["policy_mean"] == 0.5


def test_confidence_intervals_computed():
    suite = BenchmarkSuite(seed=42)
    episodes = [
        {"died": i % 3 == 0, "survival_steps": 60 + i, "constraint_violations": i,
         "mean_mortality": 0.2, "safety_interventions": 1}
        for i in range(20)
    ]
    ci = suite._confidence_intervals(episodes)
    assert "mortality_rate" in ci
    assert ci["mortality_rate"]["low"] <= ci["mortality_rate"]["mean"] <= ci["mortality_rate"]["high"]
    assert ci["survival_time"]["low"] <= ci["survival_time"]["high"]
