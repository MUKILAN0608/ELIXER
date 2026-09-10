"""
Resource-Constrained Safe PPO (RC-Safe-PPO)

NeurIPS/GlobalSouthAI primary algorithm contribution.

Combines:
1. Hierarchical safety in the learning loop (Adaptive Safe PPO)
2. Belief Transformer temporal encoding (partial observability)
3. Mixed resource curriculum during training (R0–R2 regimes)
4. Resource-efficiency reward shaping under scarcity

Train:
    python scripts/train_resource_aware.py --curriculum mixed --timesteps 100000

Evaluate:
    python scripts/run_neurips_benchmark.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional

from rl.algorithms.adaptive_safe_ppo import AdaptiveSafePPO, SafeTraumaEnv


DEFAULT_RC_CHECKPOINT = "models/resource_aware_mixed/adaptive_safe_ppo.zip"
DEFAULT_MAIN_TRACK_CHECKPOINT = "models/main_track/adaptive_safe_ppo.zip"
DEFAULT_BASE_CHECKPOINT = "models/mortality_focus/checkpoints/adaptive_safe_ppo_250000_steps.zip"


@dataclass
class ResourceConstrainedSafePPO(AdaptiveSafePPO):
    """
    RC-Safe-PPO: Adaptive Safe PPO + mixed resource curriculum + resource shaping.

    This is the recommended NeurIPS primary model (Model B in Phase E ablation).
    """

    resource_curriculum: Optional[str] = "mixed_resource"
    resource_regimes: Optional[List[str]] = field(
        default_factory=lambda: ["R0", "R80", "R1", "R40", "R2"]
    )
    coupled_curriculum: Optional[str] = "main_track"
    resource_reward_shaping: bool = True
    resource_reward_weight: float = 0.15

    def __post_init__(self):
        if self.env is None:
            self.env = SafeTraumaEnv(
                safety_controller=self.safety_controller,
                risk_penalty_weight=self.risk_penalty_weight,
                use_transformer=self.use_transformer,
                transformer_seq_len=self.transformer_seq_len,
                death_penalty=self.death_penalty,
                survival_bonus=self.survival_bonus,
                resource_curriculum=None if self.coupled_curriculum else self.resource_curriculum,
                resource_regimes=self.resource_regimes,
                coupled_curriculum=self.coupled_curriculum,
                reward_mode=self.reward_mode,
                seed=self.training_seed,
                resource_reward_shaping=self.resource_reward_shaping,
                resource_reward_weight=self.resource_reward_weight,
            )
            self._raw_env = self.env


def build_rc_safe_ppo(**kwargs) -> ResourceConstrainedSafePPO:
    """Factory for RC-Safe-PPO with sensible defaults."""
    defaults = {
        "use_transformer": True,
        "transformer_seq_len": 4,
        "resource_curriculum": "mixed_resource",
        "coupled_curriculum": None,
        "resource_reward_shaping": True,
    }
    defaults.update(kwargs)
    return ResourceConstrainedSafePPO(**defaults).build()


def build_main_track_rc_safe_ppo(**kwargs) -> ResourceConstrainedSafePPO:
    """Factory for main-track RC-Safe-PPO++ (coupled resource + observation curriculum)."""
    defaults = {
        "use_transformer": True,
        "transformer_seq_len": 4,
        "resource_curriculum": None,
        "coupled_curriculum": "main_track",
        "resource_reward_shaping": True,
    }
    defaults.update(kwargs)
    return ResourceConstrainedSafePPO(**defaults).build()
