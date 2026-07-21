"""Hybrid and multi-mode learning orchestrator."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

from rl.expert.expert_policy import ExpertPolicy
from rl.offline.behavior_cloning import BehaviorCloningAgent


class LearningMode(str, Enum):
    PURE_RL = "pure_rl"
    OFFLINE_RL = "offline_rl"
    HYBRID = "hybrid"
    EXPERT_GUIDED = "expert_guided"


@dataclass
class HybridTrainer:
    """
    Orchestrates switching between pure RL, offline pretraining,
    hybrid fine-tuning, and expert-guided learning.
    """

    mode: LearningMode = LearningMode.PURE_RL
    expert: ExpertPolicy = None
    bc_agent: Optional[BehaviorCloningAgent] = None
    expert_mix_ratio: float = 0.3

    def __post_init__(self):
        if self.expert is None:
            self.expert = ExpertPolicy()
        if self.bc_agent is None:
            self.bc_agent = BehaviorCloningAgent()

    def pretrain_offline(self, env, n_episodes: int = 100) -> float:
        """Generate expert demos and behavior-clone."""
        demos = self.expert.generate_demonstrations(env, n_episodes)
        return self.bc_agent.train(demos)

    def select_action(self, state, rl_policy) -> int:
        """Action selection based on learning mode."""
        if self.mode == LearningMode.PURE_RL:
            action, _ = rl_policy.predict(state)
            return int(action)

        if self.mode == LearningMode.OFFLINE_RL:
            action, _ = self.bc_agent.predict(state)
            return int(action)

        if self.mode == LearningMode.EXPERT_GUIDED:
            import random
            if random.random() < self.expert_mix_ratio:
                action, _ = self.expert.predict(state)
                return int(action)
            action, _ = rl_policy.predict(state)
            return int(action)

        # HYBRID: blend BC initialization with RL
        action, _ = rl_policy.predict(state)
        return int(action)

    def fine_tune_online(self, rl_policy, env, timesteps: int = 10000) -> Any:
        """Online fine-tuning after offline pretraining."""
        return rl_policy.learn(total_timesteps=timesteps)
