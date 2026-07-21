"""Tests for ELIXIR RL environment."""

import numpy as np
import pytest

from env.trauma_env import TraumaEnv, make_vector_env
from simulator.digital_twin import TraumaDigitalTwin


class TestTraumaEnv:
    def test_reset_step(self):
        env = TraumaEnv(seed=42)
        state, info = env.reset()
        assert state.shape == (12,)
        assert "phenotype" in info

        action = env.action_space.sample()
        next_state, reward, term, trunc, info = env.step(action)
        assert next_state.shape == (12,)
        assert isinstance(reward, float)

    def test_safety_integration(self):
        env = TraumaEnv(use_safety=True, seed=42)
        state, _ = env.reset()
        next_state, reward, term, trunc, info = env.step(0)
        assert "safety_interventions" in info
        assert "constraint_violation" in info

    def test_digital_twin(self):
        twin = TraumaDigitalTwin(seed=42, severity="moderate")
        state = twin.reset()
        assert len(state) == 12
        next_state, done = twin.step(1)
        assert not done or twin.time_step > 0

    def test_episode_terminates(self):
        env = TraumaEnv(seed=42, max_steps=5)
        env.reset()
        for _ in range(10):
            _, _, term, trunc, _ = env.step(0)
            if term or trunc:
                break
        assert term or trunc
