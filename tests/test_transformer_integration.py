"""Tests for Belief Transformer integration with Adaptive Safe PPO."""

import numpy as np
import pytest


class TestTransformerIntegration:
    def test_state_history_wrapper(self):
        from env.trauma_env import TraumaEnv
        from rl.algorithms.transformer_policy import StateHistoryWrapper

        env = StateHistoryWrapper(TraumaEnv(seed=42), seq_len=8)
        obs, _ = env.reset()
        assert obs.shape == (12 * 8,)

        obs2, _, _, _, _ = env.step(1)
        assert obs2.shape == (12 * 8,)

    def test_transformer_feature_extractor(self):
        pytest.importorskip("torch")
        from gymnasium import spaces
        from rl.algorithms.transformer_policy import TransformerFeaturesExtractor
        import torch as th

        obs_space = spaces.Box(low=-1, high=1, shape=(96,), dtype=np.float32)
        extractor = TransformerFeaturesExtractor(obs_space, features_dim=64, seq_len=8)
        batch = th.randn(4, 96)
        out = extractor(batch)
        assert out.shape == (4, 64)

    def test_adaptive_safe_ppo_with_transformer_builds(self):
        pytest.importorskip("stable_baselines3")
        from rl.algorithms.adaptive_safe_ppo import AdaptiveSafePPO

        agent = AdaptiveSafePPO(use_transformer=True, n_steps=64, batch_size=32).build()
        assert agent._model is not None
        obs, _ = agent.env.reset()
        assert len(obs) == 96

        action, _ = agent.predict(obs)
        assert 0 <= action <= 5

    def test_adaptive_safe_ppo_without_transformer(self):
        pytest.importorskip("stable_baselines3")
        from rl.algorithms.adaptive_safe_ppo import AdaptiveSafePPO

        agent = AdaptiveSafePPO(use_transformer=False, n_steps=64, batch_size=32).build()
        obs, _ = agent.env.reset()
        assert len(obs) == 12
