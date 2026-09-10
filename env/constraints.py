"""
Configurable resource and observation constraints for ELIXIR research experiments.

Supports reproducible stress-testing under resource scarcity and partial observability
without modifying core simulator dynamics.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Per-action resource costs (action index 0–5)
ACTION_BLOOD_COST = np.array([0, 0, 0, 1, 1, 2], dtype=np.float32)
ACTION_FLUID_COST = np.array([0, 500, 800, 300, 0, 600], dtype=np.float32)
ACTION_IS_INTERVENTION = np.array([0, 1, 1, 1, 1, 1], dtype=np.int32)

# Reference full-episode budgets (simulation stress-test baselines, not clinical thresholds)
DEFAULT_FULL_BLOOD_BUDGET = 200.0
DEFAULT_FULL_FLUID_BUDGET = 80_000.0
DEFAULT_FULL_INTERVENTION_BUDGET = 120.0


@dataclass
class ResourceConstraintConfig:
    enabled: bool = False
    blood_budget: Dict[str, Any] = field(default_factory=lambda: {"mode": "percentage", "value": 100})
    fluid_budget: Dict[str, Any] = field(default_factory=lambda: {"mode": "percentage", "value": 100})
    intervention_budget: Dict[str, Any] = field(default_factory=lambda: {"mode": "percentage", "value": 100})
    full_blood_budget: float = DEFAULT_FULL_BLOOD_BUDGET
    full_fluid_budget: float = DEFAULT_FULL_FLUID_BUDGET
    full_intervention_budget: float = DEFAULT_FULL_INTERVENTION_BUDGET

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "ResourceConstraintConfig":
        if not data:
            return cls()
        return cls(
            enabled=bool(data.get("enabled", False)),
            blood_budget=dict(data.get("blood_budget", {"mode": "percentage", "value": 100})),
            fluid_budget=dict(data.get("fluid_budget", {"mode": "percentage", "value": 100})),
            intervention_budget=dict(data.get("intervention_budget", {"mode": "percentage", "value": 100})),
            full_blood_budget=float(data.get("full_blood_budget", DEFAULT_FULL_BLOOD_BUDGET)),
            full_fluid_budget=float(data.get("full_fluid_budget", DEFAULT_FULL_FLUID_BUDGET)),
            full_intervention_budget=float(data.get("full_intervention_budget", DEFAULT_FULL_INTERVENTION_BUDGET)),
        )


@dataclass
class ObservationConstraintConfig:
    enabled: bool = False
    availability: float = 1.0
    delay_steps: int = 0
    mask_mode: str = "random"  # random | physiological | derived
    mask_fill: str = "unknown"  # unknown (mid-range sentinel) | zero

    # 12-dim indices: BP, HR, SpO2, lactate, blood_loss, GCS, urine,
    # organ_stress, reserve, micro, shock, mortality_risk
    PHYSIOLOGICAL_DIMS: tuple = (0, 1, 2, 3, 5, 6)
    DERIVED_DIMS: tuple = (7, 9, 10, 11)
    CONTEXT_DIMS: tuple = (4, 8)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "ObservationConstraintConfig":
        if not data:
            return cls()
        return cls(
            enabled=bool(data.get("enabled", False)),
            availability=float(data.get("availability", 1.0)),
            delay_steps=int(data.get("delay_steps", 0)),
            mask_mode=str(data.get("mask_mode", "random")),
            mask_fill=str(data.get("mask_fill", "unknown")),
        )


def _resolve_budget(spec: Dict[str, Any], full_budget: float) -> float:
    mode = spec.get("mode", "percentage")
    value = float(spec.get("value", 100))
    if mode == "percentage":
        return full_budget * (value / 100.0)
    if mode == "absolute":
        return value
    raise ValueError(f"Unknown budget mode: {mode}")


@dataclass
class ResourceBudgetManager:
    """Tracks and enforces per-episode treatment resource budgets."""

    config: ResourceConstraintConfig
    blood_used: float = 0.0
    fluid_used: float = 0.0
    interventions_used: float = 0.0
    blood_budget: float = field(init=False)
    fluid_budget: float = field(init=False)
    intervention_budget: float = field(init=False)
    exhaustion_events: int = 0
    blocked_actions: int = 0

    def __post_init__(self) -> None:
        self.blood_budget = _resolve_budget(self.config.blood_budget, self.config.full_blood_budget)
        self.fluid_budget = _resolve_budget(self.config.fluid_budget, self.config.full_fluid_budget)
        self.intervention_budget = _resolve_budget(
            self.config.intervention_budget, self.config.full_intervention_budget
        )

    def reset(self) -> None:
        self.blood_used = 0.0
        self.fluid_used = 0.0
        self.interventions_used = 0.0
        self.exhaustion_events = 0
        self.blocked_actions = 0

    def _action_fits(self, action: int) -> bool:
        blood = float(ACTION_BLOOD_COST[action])
        fluid = float(ACTION_FLUID_COST[action])
        intervention = float(ACTION_IS_INTERVENTION[action])
        return (
            self.blood_used + blood <= self.blood_budget + 1e-9
            and self.fluid_used + fluid <= self.fluid_budget + 1e-9
            and self.interventions_used + intervention <= self.intervention_budget + 1e-9
        )

    def apply(self, action: int) -> Tuple[int, Dict[str, Any]]:
        """Downgrade action if budgets would be exceeded. Never grants extra resources."""
        if not self.config.enabled:
            return int(action), {"resource_blocked": False, "resource_downgraded": False}

        original = int(action)
        if self._action_fits(original):
            return original, {"resource_blocked": False, "resource_downgraded": False}

        # Search lower-intensity actions that fit budget (prefer closest feasible)
        for candidate in range(original, -1, -1):
            if self._action_fits(candidate):
                downgraded = candidate != original
                if downgraded:
                    self.blocked_actions += 1
                return candidate, {
                    "resource_blocked": candidate == 0 and original > 0,
                    "resource_downgraded": downgraded,
                    "original_action": original,
                }

        self.exhaustion_events += 1
        self.blocked_actions += 1
        return 0, {
            "resource_blocked": True,
            "resource_downgraded": True,
            "original_action": original,
        }

    def record(self, action: int) -> None:
        if not self.config.enabled:
            return
        self.blood_used += float(ACTION_BLOOD_COST[action])
        self.fluid_used += float(ACTION_FLUID_COST[action])
        self.interventions_used += float(ACTION_IS_INTERVENTION[action])

    def summary(self) -> Dict[str, float]:
        return {
            "blood_used": self.blood_used,
            "fluid_used": self.fluid_used,
            "interventions_used": self.interventions_used,
            "blood_budget": self.blood_budget,
            "fluid_budget": self.fluid_budget,
            "intervention_budget": self.intervention_budget,
            "blood_remaining": max(0.0, self.blood_budget - self.blood_used),
            "fluid_remaining": max(0.0, self.fluid_budget - self.fluid_used),
            "intervention_remaining": max(0.0, self.intervention_budget - self.interventions_used),
            "resource_exhaustion_events": float(self.exhaustion_events),
            "resource_blocked_actions": float(self.blocked_actions),
        }


@dataclass
class ObservationMaskManager:
    """Applies deterministic partial observability and observation delay."""

    config: ObservationConstraintConfig
    obs_dim: int = 12
    obs_low: np.ndarray = field(default_factory=lambda: np.zeros(12, dtype=np.float32))
    obs_high: np.ndarray = field(default_factory=lambda: np.ones(12, dtype=np.float32))
    _history: deque = field(default_factory=deque, init=False)
    _visible_indices: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int32), init=False)
    _always_hidden: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int32), init=False)
    _episode_seed: int = 0

    def reset(self, seed: Optional[int] = None) -> None:
        self._history.clear()
        self._episode_seed = int(seed or 0)
        self._always_hidden = self._compute_always_hidden()
        self._visible_indices = self._compute_visible_indices()

    def _candidate_dims(self) -> np.ndarray:
        mode = self.config.mask_mode
        if mode == "physiological":
            return np.array(self.config.PHYSIOLOGICAL_DIMS, dtype=np.int32)
        if mode == "derived":
            return np.array(self.config.PHYSIOLOGICAL_DIMS + self.config.CONTEXT_DIMS, dtype=np.int32)
        return np.arange(self.obs_dim, dtype=np.int32)

    def _compute_always_hidden(self) -> np.ndarray:
        if not self.config.enabled:
            return np.array([], dtype=np.int32)
        if self.config.mask_mode == "derived":
            return np.array(self.config.DERIVED_DIMS, dtype=np.int32)
        return np.array([], dtype=np.int32)

    def _compute_visible_indices(self) -> np.ndarray:
        if not self.config.enabled or self.config.availability >= 1.0:
            all_dims = np.arange(self.obs_dim, dtype=np.int32)
            hidden = set(self._always_hidden.tolist())
            return np.array([d for d in all_dims if d not in hidden], dtype=np.int32)

        candidates = self._candidate_dims()
        hidden = set(self._always_hidden.tolist())
        pool = np.array([d for d in candidates if d not in hidden], dtype=np.int32)
        if len(pool) == 0:
            return np.array([], dtype=np.int32)

        n_visible = max(1, int(round(len(pool) * self.config.availability)))
        rng = np.random.default_rng(self._episode_seed)
        visible = rng.choice(pool, size=min(n_visible, len(pool)), replace=False)
        return np.sort(visible)

    def _fill_value(self, dim: int) -> float:
        if self.config.mask_fill == "zero":
            return 0.0
        return float((self.obs_low[dim] + self.obs_high[dim]) / 2.0)

    def process(self, true_state: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        state = np.asarray(true_state, dtype=np.float32).copy()
        self._history.append(state.copy())
        max_history = max(1, self.config.delay_steps + 1)
        while len(self._history) > max_history:
            self._history.popleft()

        if self.config.enabled and self.config.delay_steps > 0:
            if len(self._history) <= self.config.delay_steps:
                delayed = np.array([self._fill_value(i) for i in range(self.obs_dim)], dtype=np.float32)
            else:
                delayed = self._history[-(self.config.delay_steps + 1)].copy()
            state = delayed

        masked = state.copy()
        if self.config.enabled and (self.config.availability < 1.0 or len(self._always_hidden) > 0):
            visible = set(self._visible_indices.tolist())
            hidden = set(self._always_hidden.tolist())
            for dim in range(self.obs_dim):
                if dim in hidden or dim not in visible:
                    masked[dim] = self._fill_value(dim)

        return masked.astype(np.float32), {
            "observation_availability": self.config.availability,
            "observation_delay_steps": self.config.delay_steps,
            "observation_mask_mode": self.config.mask_mode,
            "visible_observation_dims": self._visible_indices.tolist(),
            "always_hidden_dims": self._always_hidden.tolist(),
            "true_state": true_state.astype(np.float32),
        }


# Standard resource regimes (simulation stress-test levels)
RESOURCE_REGIMES = {
    "R0": ResourceConstraintConfig(
        enabled=True,
        blood_budget={"mode": "percentage", "value": 100},
        fluid_budget={"mode": "percentage", "value": 100},
        intervention_budget={"mode": "percentage", "value": 100},
    ),
    "R1": ResourceConstraintConfig(
        enabled=True,
        blood_budget={"mode": "percentage", "value": 60},
        fluid_budget={"mode": "percentage", "value": 60},
        intervention_budget={"mode": "percentage", "value": 60},
    ),
    "R2": ResourceConstraintConfig(
        enabled=True,
        blood_budget={"mode": "percentage", "value": 30},
        fluid_budget={"mode": "percentage", "value": 30},
        intervention_budget={"mode": "percentage", "value": 30},
    ),
    "R80": ResourceConstraintConfig(
        enabled=True,
        blood_budget={"mode": "percentage", "value": 80},
        fluid_budget={"mode": "percentage", "value": 80},
        intervention_budget={"mode": "percentage", "value": 80},
    ),
    "R40": ResourceConstraintConfig(
        enabled=True,
        blood_budget={"mode": "percentage", "value": 40},
        fluid_budget={"mode": "percentage", "value": 40},
        intervention_budget={"mode": "percentage", "value": 40},
    ),
    "R20": ResourceConstraintConfig(
        enabled=True,
        blood_budget={"mode": "percentage", "value": 20},
        fluid_budget={"mode": "percentage", "value": 20},
        intervention_budget={"mode": "percentage", "value": 20},
    ),
}
