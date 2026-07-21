"""Research module registry — distinguishes original contributions from baselines."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List


class ModuleCategory(str, Enum):
    BASELINE = "baseline"
    ORIGINAL = "original_contribution"
    EXTENSION = "research_extension"


@dataclass
class ResearchModule:
    name: str
    category: ModuleCategory
    description: str
    paper_section: str


RESEARCH_REGISTRY: Dict[str, ResearchModule] = {
    "ppo": ResearchModule(
        "PPO", ModuleCategory.BASELINE,
        "Proximal Policy Optimization (Schulman et al.)",
        "Baselines",
    ),
    "dqn": ResearchModule(
        "DQN", ModuleCategory.BASELINE,
        "Deep Q-Network baseline",
        "Baselines",
    ),
    "sac": ResearchModule(
        "SAC", ModuleCategory.BASELINE,
        "Soft Actor-Critic baseline",
        "Baselines",
    ),
    "td3": ResearchModule(
        "TD3", ModuleCategory.BASELINE,
        "Twin Delayed DDPG baseline",
        "Baselines",
    ),
    "adaptive_safe_ppo": ResearchModule(
        "Adaptive Safe PPO", ModuleCategory.ORIGINAL,
        "Safety-integrated PPO with Lagrangian constraints and risk-aware shaping",
        "Method: Adaptive Safe RL",
    ),
    "hierarchical_safety": ResearchModule(
        "Hierarchical Safety", ModuleCategory.ORIGINAL,
        "5-level safety architecture integrated into learning loop",
        "Method: Safety Architecture",
    ),
    "risk_aware_reward": ResearchModule(
        "Risk-Aware Reward", ModuleCategory.ORIGINAL,
        "CVaR-style mortality penalties with meta-adaptive weighting",
        "Method: Reward Design",
    ),
    "coupled_physiology": ResearchModule(
        "Coupled Physiology", ModuleCategory.ORIGINAL,
        "Multi-subsystem digital twin with PK/PD delays",
        "Method: Digital Twin",
    ),
    "belief_transformer": ResearchModule(
        "Belief Transformer", ModuleCategory.EXTENSION,
        "Temporal state encoding via Transformer encoder",
        "Extensions",
    ),
    "distributional_rl": ResearchModule(
        "Distributional RL", ModuleCategory.EXTENSION,
        "Quantile regression value network (QR-DQN style)",
        "Extensions",
    ),
    "bayesian_mortality": ResearchModule(
        "Bayesian Mortality", ModuleCategory.EXTENSION,
        "MC-dropout uncertainty estimation for mortality risk",
        "Extensions",
    ),
    "world_model": ResearchModule(
        "World Model", ModuleCategory.EXTENSION,
        "Learned dynamics model for planning",
        "Extensions",
    ),
    "counterfactual": ResearchModule(
        "Counterfactual Evaluation", ModuleCategory.EXTENSION,
        "What-if intervention analysis",
        "Extensions",
    ),
    "curriculum": ResearchModule(
        "Curriculum Learning", ModuleCategory.EXTENSION,
        "Progressive severity-based training curriculum",
        "Extensions",
    ),
    "quantum_hybrid": ResearchModule(
        "Quantum Hybrid", ModuleCategory.EXTENSION,
        "PennyLane VQC layer on Belief Transformer features (integrated in Adaptive Safe PPO)",
        "Extensions",
    ),
    "neuro_symbolic": ResearchModule(
        "Neuro-Symbolic AI", ModuleCategory.EXTENSION,
        "Clinical rule engine + differentiable symbolic encoder fused with neural beliefs",
        "Extensions",
    ),
    "full_hybrid": ResearchModule(
        "Neuro-Symbolic Quantum Hybrid", ModuleCategory.EXTENSION,
        "Belief Transformer + clinical rules + PennyLane VQC in unified Adaptive Safe PPO pipeline",
        "Extensions",
    ),
}


def list_original_contributions() -> List[ResearchModule]:
    return [m for m in RESEARCH_REGISTRY.values() if m.category == ModuleCategory.ORIGINAL]


def list_baselines() -> List[ResearchModule]:
    return [m for m in RESEARCH_REGISTRY.values() if m.category == ModuleCategory.BASELINE]
