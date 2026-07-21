"""Tests for ELIXIR explainability and expert policy."""

import numpy as np
import pytest

from explainability.explainer import ELIXIRExplainer, ACTION_NAMES
from rl.expert.expert_policy import ExpertPolicy


class TestExplainability:
    def test_explanation_generation(self):
        explainer = ELIXIRExplainer()
        state = np.array([70, 110, 88, 6, 3, 12, 20, 0.3, 0.7, 0.8, 1.5, 0.4])
        explanation = explainer.explain(state, action=2)
        assert explanation.action == 2
        assert len(explanation.reasoning) > 0
        assert len(explanation.primary_drivers) > 0

    def test_to_dict(self):
        explainer = ELIXIRExplainer()
        state = np.array([90, 90, 95, 2, 1, 14, 40, 0.1, 0.9, 0.9, 1.0, 0.1])
        exp = explainer.explain(state, action=0)
        d = explainer.to_dict(exp)
        assert "confidence" in d
        assert "reasoning" in d


class TestExpertPolicy:
    def test_predict(self):
        expert = ExpertPolicy()
        stable = np.array([100, 80, 96, 2, 1, 14, 40, 0.1, 0.9, 0.9, 0.8, 0.1])
        critical = np.array([50, 130, 65, 9, 8, 8, 5, 0.6, 0.3, 0.3, 2.5, 0.85])

        assert expert.predict(stable)[0] <= 1
        assert expert.predict(critical)[0] == 5

    def test_generate_demonstrations(self):
        from env.trauma_env import TraumaEnv
        expert = ExpertPolicy()
        env = TraumaEnv(seed=42)
        demos = expert.generate_demonstrations(env, n_episodes=3, seed=42)
        assert len(demos) == 3
        assert len(demos[0]["states"]) > 0
