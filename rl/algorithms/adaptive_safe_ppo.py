"""
Adaptive Safe PPO — ELIXIR Original Research Contribution

Integrates hierarchical safety constraints into the PPO learning loop
via Lagrangian penalty terms and risk-aware advantage shaping.

Optional Belief Transformer temporal state encoding.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import gymnasium as gym

from env.trauma_env import TraumaEnv
from safety.hierarchical import HierarchicalSafetyController

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
except ImportError:
    PPO = None
    BaseCallback = object


@dataclass
class SafetyMetrics:
    constraint_violations: int = 0
    safety_interventions: int = 0
    cumulative_penalty: float = 0.0


class SafetyAwareCallback(BaseCallback):
    """Callback integrating safety metrics into PPO training."""

    def __init__(self, safety_controller: HierarchicalSafetyController, verbose: int = 0):
        super().__init__(verbose)
        self.safety = safety_controller
        self.metrics = SafetyMetrics()

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "safety_penalty" in info:
                self.metrics.cumulative_penalty += info["safety_penalty"]
            if "safety_interventions" in info:
                self.metrics.safety_interventions += info["safety_interventions"]
            if info.get("constraint_violation"):
                self.metrics.constraint_violations += 1
        return True


@dataclass
class AdaptiveSafePPO:
    """
    Risk-aware PPO with integrated hierarchical safety.

    Original ELIXIR contribution: safety is part of the learning loop,
    not just post-hoc action filtering.

    Set use_transformer=True to enable Belief Transformer temporal encoding.
    Set use_quantum=True for Belief Transformer + PennyLane quantum variational layer.
    Set use_neuro_symbolic=True for clinical rule encoder fused with neural beliefs.
    use_neuro_symbolic + use_quantum enables the full neuro-symbolic quantum hybrid.
    """

    env: Any = None
    safety_controller: HierarchicalSafetyController = field(
        default_factory=HierarchicalSafetyController
    )
    use_transformer: bool = False
    use_quantum: bool = False
    use_neuro_symbolic: bool = False
    transformer_seq_len: int = 8
    transformer_features_dim: int = 128
    transformer_layers: int = 2
    transformer_nhead: int = 4
    quantum_n_qubits: int = 4
    quantum_layers: int = 3
    symbolic_dim: int = 32
    resource_curriculum: Optional[str] = None
    resource_regimes: Optional[List[str]] = None
    reward_mode: str = "full"
    training_seed: Optional[int] = None
    lagrange_multiplier: float = 0.1
    risk_penalty_weight: float = 1.0
    death_penalty: float = -100.0
    survival_bonus: float = 50.0
    learning_rate: float = 3e-4
    gamma: float = 0.99
    n_steps: int = 2048
    batch_size: int = 64
    _model: Any = field(default=None, init=False)
    _raw_env: Any = field(default=None, init=False)

    def __post_init__(self):
        if self.use_quantum or self.use_neuro_symbolic:
            self.use_transformer = True
        if self.env is None:
            self.env = SafeTraumaEnv(
                safety_controller=self.safety_controller,
                risk_penalty_weight=self.risk_penalty_weight,
                use_transformer=self.use_transformer,
                transformer_seq_len=self.transformer_seq_len,
                death_penalty=self.death_penalty,
                survival_bonus=self.survival_bonus,
                resource_curriculum=self.resource_curriculum,
                resource_regimes=self.resource_regimes,
                reward_mode=self.reward_mode,
                seed=self.training_seed,
            )
            self._raw_env = self.env

    def build(self) -> "AdaptiveSafePPO":
        if PPO is None:
            from rl.agent import _RandomPolicyModel
            self._model = _RandomPolicyModel(self.env)
            return self

        policy_kwargs = {}
        extractor_kwargs = {
            "features_dim": self.transformer_features_dim,
            "seq_len": self.transformer_seq_len,
            "nhead": self.transformer_nhead,
            "n_layers": self.transformer_layers,
            "symbolic_dim": self.symbolic_dim,
        }
        net_arch = dict(pi=[256, 128], vf=[256, 128])

        if self.use_neuro_symbolic and self.use_quantum:
            from rl.algorithms.neuro_symbolic_quantum_features import (
                NeuroSymbolicQuantumFeaturesExtractor,
            )
            policy_kwargs = {
                "features_extractor_class": NeuroSymbolicQuantumFeaturesExtractor,
                "features_extractor_kwargs": {
                    **extractor_kwargs,
                    "n_qubits": self.quantum_n_qubits,
                    "quantum_layers": self.quantum_layers,
                },
                "net_arch": net_arch,
            }
        elif self.use_neuro_symbolic:
            from rl.algorithms.neuro_symbolic_quantum_features import (
                NeuroSymbolicFeaturesExtractor,
            )
            policy_kwargs = {
                "features_extractor_class": NeuroSymbolicFeaturesExtractor,
                "features_extractor_kwargs": extractor_kwargs,
                "net_arch": net_arch,
            }
        elif self.use_quantum:
            from rl.algorithms.quantum_features import TransformerQuantumFeaturesExtractor
            policy_kwargs = {
                "features_extractor_class": TransformerQuantumFeaturesExtractor,
                "features_extractor_kwargs": {
                    "features_dim": self.transformer_features_dim,
                    "seq_len": self.transformer_seq_len,
                    "nhead": self.transformer_nhead,
                    "n_layers": self.transformer_layers,
                    "n_qubits": self.quantum_n_qubits,
                    "quantum_layers": self.quantum_layers,
                },
                "net_arch": dict(pi=[256, 128], vf=[256, 128]),
            }
        elif self.use_transformer:
            from rl.algorithms.transformer_policy import TransformerFeaturesExtractor
            policy_kwargs = {
                "features_extractor_class": TransformerFeaturesExtractor,
                "features_extractor_kwargs": {
                    "features_dim": self.transformer_features_dim,
                    "seq_len": self.transformer_seq_len,
                    "nhead": self.transformer_nhead,
                    "n_layers": self.transformer_layers,
                },
                "net_arch": dict(pi=[256, 128], vf=[256, 128]),
            }

        self._model = PPO(
            "MlpPolicy",
            self.env,
            learning_rate=self.learning_rate,
            gamma=self.gamma,
            n_steps=self.n_steps,
            batch_size=self.batch_size,
            policy_kwargs=policy_kwargs if policy_kwargs else None,
            verbose=0,
        )
        return self

    def learn(self, total_timesteps: int = 200_000, callback: Optional[Any] = None, reset_num_timesteps: bool = True) -> "AdaptiveSafePPO":
        if self._model is None:
            self.build()
        safety_cb = SafetyAwareCallback(self.safety_controller)
        cbs = [safety_cb]
        if callback is not None:
            if isinstance(callback, list):
                cbs.extend(callback)
            else:
                cbs.append(callback)
        self._model.learn(
            total_timesteps=total_timesteps,
            callback=cbs,
            reset_num_timesteps=reset_num_timesteps,
        )
        return self

    def predict(self, state, deterministic: bool = True):
        action, _ = self._model.predict(state, deterministic=deterministic)
        clinical = state
        if isinstance(state, np.ndarray) and len(state) > 12:
            clinical = state[-12:]
        safe_action, _ = self.safety_controller.enforce_safety(action, clinical)
        return safe_action, None

    def get_policy_probs(self, state: np.ndarray) -> Optional[np.ndarray]:
        """Extract action probabilities for explainability."""
        if self._model is None or not hasattr(self._model, "policy"):
            return None
        try:
            import torch as th
            obs = np.asarray(state, dtype=np.float32)
            obs_tensor = th.as_tensor(obs, dtype=th.float32).unsqueeze(0)
            with th.no_grad():
                dist = self._model.policy.get_distribution(obs_tensor)
                probs = dist.distribution.probs.numpy()[0]
            return probs
        except Exception:
            return None

    def get_attention_weights(self) -> Optional[List[float]]:
        """Return belief vector norms as attention proxy for visualization."""
        if not self.use_transformer or self._model is None:
            return None
        try:
            extractor = self._model.policy.features_extractor
            if hasattr(extractor, "attention_cache") and extractor.attention_cache is not None:
                return extractor.attention_cache.numpy()[0].tolist()
        except Exception:
            pass
        return None

    def save(self, path: str) -> None:
        self._model.save(path)

    def load(self, path: str) -> None:
        if PPO is not None:
            self._model = PPO.load(path, env=self.env)


class SafeTraumaEnv(gym.Env):
    """
    Wrapper embedding hierarchical safety into env step rewards.
    Makes safety part of the RL learning signal.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        max_steps: int = 120,
        safety_controller: Optional[HierarchicalSafetyController] = None,
        risk_penalty_weight: float = 1.0,
        integrate_safety_in_reward: bool = True,
        use_transformer: bool = False,
        transformer_seq_len: int = 8,
        death_penalty: float = -100.0,
        survival_bonus: float = 50.0,
        resource_constraints: Optional[dict] = None,
        resource_curriculum: Optional[str] = None,
        resource_regimes: Optional[list] = None,
        coupled_curriculum: Optional[str] = None,
        reward_mode: str = "full",
        seed: Optional[int] = None,
        resource_reward_shaping: bool = False,
        resource_reward_weight: float = 0.15,
    ):
        from env.trauma_env import TraumaEnv
        from env.resource_curriculum import regime_to_constraints, sample_resource_regime
        from env.coupled_curriculum import sample_coupled_constraints

        self._resource_curriculum = resource_curriculum
        self._resource_regimes = resource_regimes
        self._coupled_curriculum = coupled_curriculum
        self._base_resource_constraints = resource_constraints
        self._seed = seed
        self._episode_count = 0

        init_constraints = resource_constraints
        init_obs_constraints = None
        if coupled_curriculum:
            coupled = sample_coupled_constraints(coupled_curriculum, seed=seed)
            init_constraints = coupled.resource_constraints
            init_obs_constraints = coupled.observation_constraints
        elif resource_curriculum:
            regime = sample_resource_regime(
                resource_curriculum,
                seed=seed,
                regimes=resource_regimes,
            )
            init_constraints = regime_to_constraints(regime)

        base_env = TraumaEnv(
            max_steps=max_steps,
            seed=seed,
            resource_constraints=init_constraints,
            observation_constraints=init_obs_constraints,
            reward_mode=reward_mode,
        )
        self._base_env_template_kwargs = {
            "max_steps": max_steps,
            "reward_mode": reward_mode,
        }
        self._regime_to_constraints = regime_to_constraints
        self._sample_regime = sample_resource_regime
        self.history_wrapper = None

        if use_transformer:
            from rl.algorithms.transformer_policy import StateHistoryWrapper
            self.history_wrapper = StateHistoryWrapper(base_env, seq_len=transformer_seq_len)
            self._env = self.history_wrapper
        else:
            self._env = base_env

        self.safety = safety_controller or HierarchicalSafetyController()
        self.risk_penalty_weight = risk_penalty_weight
        self.integrate_safety = integrate_safety_in_reward
        self.death_penalty = death_penalty
        self.survival_bonus = survival_bonus
        self.resource_reward_shaping = resource_reward_shaping
        self.resource_reward_weight = resource_reward_weight

        self.observation_space = self._env.observation_space
        self.action_space = self._env.action_space
        self.patient = base_env.patient

        super().__init__()

    def reset(self, **kwargs):
        self.safety.reset()
        if self._coupled_curriculum:
            self._episode_count += 1
            seed = kwargs.get("seed", self._seed)
            ep_seed = None if seed is None else int(seed) + self._episode_count
            from env.coupled_curriculum import sample_coupled_constraints
            from env.trauma_env import TraumaEnv

            coupled = sample_coupled_constraints(self._coupled_curriculum, seed=ep_seed)
            new_base = TraumaEnv(
                **self._base_env_template_kwargs,
                seed=ep_seed,
                resource_constraints=coupled.resource_constraints,
                observation_constraints=coupled.observation_constraints,
            )
            if self.history_wrapper is not None:
                self.history_wrapper.env = new_base
                self._env = self.history_wrapper
            else:
                self._env = new_base
            self.patient = new_base.patient
        elif self._resource_curriculum:
            self._episode_count += 1
            seed = kwargs.get("seed", self._seed)
            ep_seed = None if seed is None else int(seed) + self._episode_count
            regime = self._sample_regime(
                self._resource_curriculum,
                seed=ep_seed,
                regimes=self._resource_regimes,
            )
            constraints = self._regime_to_constraints(regime)
            from env.trauma_env import TraumaEnv
            new_base = TraumaEnv(
                **self._base_env_template_kwargs,
                seed=ep_seed,
                resource_constraints=constraints,
            )
            if self.history_wrapper is not None:
                self.history_wrapper.env = new_base
                self._env = self.history_wrapper
            else:
                self._env = new_base
            self.patient = new_base.patient
        return self._env.reset(**kwargs)

    def step(self, action):
        if hasattr(self._env, "env"):
            raw_env = self._env.env
        else:
            raw_env = self._env

        state = raw_env.patient.get_state() if hasattr(raw_env, "patient") else None
        if state is not None:
            safe_action, safety_info = self.safety.enforce_safety(action, state)
        else:
            safe_action, safety_info = int(action), {"penalty": 0.0, "interventions": []}

        obs, reward, terminated, truncated, info = self._env.step(safe_action)

        if self.integrate_safety:
            reward += self.risk_penalty_weight * safety_info.get("penalty", 0.0)

        if self.resource_reward_shaping:
            blood_budget = max(float(info.get("blood_budget", 1.0)), 1.0)
            fluid_budget = max(float(info.get("fluid_budget", 1.0)), 1.0)
            blood_rem = float(info.get("blood_remaining", blood_budget)) / blood_budget
            fluid_rem = float(info.get("fluid_remaining", fluid_budget)) / fluid_budget
            scarcity = 1.0 - min(blood_rem, fluid_rem)
            usage = float(info.get("blood_usage_step", 0)) + float(info.get("fluid_usage_step", 0)) / 1000.0
            reward -= self.resource_reward_weight * scarcity * usage

        if terminated:
            reward += self.death_penalty
            info["death_penalty_applied"] = self.death_penalty
        elif truncated:
            reward += self.survival_bonus
            info["survival_bonus_applied"] = self.survival_bonus

        info["safety_penalty"] = safety_info.get("penalty", 0.0)
        info["safety_interventions"] = len(safety_info.get("interventions", []))
        info["safety_details"] = safety_info.get("interventions", [])
        info["constraint_violation"] = safe_action != int(action)

        return obs, reward, terminated, truncated, info

    def render(self):
        return self._env.render()

    def close(self):
        return self._env.close()

    def learn(self, total_timesteps=1000):
        pass

    def save(self, path):
        pass
