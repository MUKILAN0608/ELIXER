"""YAML/JSON experiment configuration loader."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class ELIXIRConfig:
    """Unified configuration for ELIXIR experiments."""

    seed: int = 42
    max_steps: int = 120
    num_envs: int = 1
    algorithm: str = "adaptive_safe_ppo"
    learning_mode: str = "pure_rl"  # pure_rl, offline_rl, hybrid, expert_guided
    scenario: Optional[str] = None
    severity: Optional[str] = None
    phenotype_preset: str = "random"
    safety_enabled: bool = True
    use_hierarchical_safety: bool = True
    use_transformer: bool = False
    use_quantum: bool = False
    use_neuro_symbolic: bool = False
    use_bayesian: bool = False
    use_distributional: bool = False
    use_world_model: bool = False
    use_curriculum: bool = False
    use_counterfactual: bool = False
    training_resource_curriculum: str = "full_resource"  # full_resource | mixed_resource | severe_resource
    training_resource_regimes: list = field(default_factory=list)
    training_coupled_curriculum: Optional[str] = None  # main_track | resource_only | observation_only
    resource_reward_shaping: bool = False
    resource_reward_weight: float = 0.15
    reward_mode: str = "full"  # full | survival_only | sparse | no_shaping
    total_timesteps: int = 200_000
    eval_episodes: int = 20
    benchmark_episodes: int = 50
    experiment_type: str = "benchmark"  # benchmark, resource, resource_aware_eval, reward_ablation, observation, ...
    resource_constraints: Dict[str, Any] = field(default_factory=dict)
    observation_constraints: Dict[str, Any] = field(default_factory=dict)
    resource_regime: Optional[str] = None  # R0, R1, R2
    observation_availability: Optional[float] = None
    train_phenotypes: list = field(default_factory=list)
    test_phenotypes: list = field(default_factory=list)
    seeds: list = field(default_factory=list)
    policies: list = field(default_factory=list)
    safety_ablation_mode: Optional[str] = None  # A, B, C, D
    checkpoint_path: Optional[str] = None
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    ablation: Dict[str, bool] = field(default_factory=dict)
    logging: Dict[str, Any] = field(default_factory=lambda: {
        "log_dir": "logs/",
        "model_dir": "models/",
        "use_tensorboard": True,
        "use_wandb": False,
    })

    @classmethod
    def from_yaml(cls, path: str) -> "ELIXIRConfig":
        try:
            import yaml
            with open(path, encoding="utf-8") as f:
                data = yaml.safe_load(f)
            return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        except ImportError:
            return cls.from_json(path.replace(".yaml", ".json"))

    @classmethod
    def from_json(cls, path: str) -> "ELIXIRConfig":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> Dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
