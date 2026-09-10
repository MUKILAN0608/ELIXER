"""Physics-aware action shield for ELIXIR-PINN."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

import numpy as np

from pinn.constraints import PhysiologicalBounds
from pinn.model import ELIXIRPINN
from pinn.residual import ACTION_DIM


@dataclass
class PhysicsShieldMetrics:
    proposed_actions: int = 0
    rejected_actions: int = 0
    replacement_actions: int = 0
    physics_violations: int = 0
    policy_agreements: int = 0

    @property
    def shield_intervention_rate(self) -> float:
        if self.proposed_actions == 0:
            return 0.0
        return (self.rejected_actions + self.replacement_actions) / self.proposed_actions

    @property
    def policy_agreement_rate(self) -> float:
        if self.proposed_actions == 0:
            return 0.0
        return self.policy_agreements / self.proposed_actions

    def to_dict(self) -> Dict[str, float]:
        return {
            "proposed_actions": self.proposed_actions,
            "rejected_actions": self.rejected_actions,
            "replacement_actions": self.replacement_actions,
            "physics_violations": self.physics_violations,
            "shield_intervention_rate": self.shield_intervention_rate,
            "policy_agreement_rate": self.policy_agreement_rate,
        }


@dataclass
class PhysicsAwareShield:
    """
    Filters candidate actions through A_feasible = A_action ∩ A_physics ∩ A_resource.
    Resource checks delegated to env; physics via PINN prediction.
    """

    pinn: ELIXIRPINN
    bounds: PhysiologicalBounds = field(default_factory=PhysiologicalBounds.default)
    max_uncertainty: float = 0.5
    metrics: PhysicsShieldMetrics = field(default_factory=PhysicsShieldMetrics)

    def feasible_actions(self, state: np.ndarray, resource_blocked: Optional[Set[int]] = None) -> List[int]:
        resource_blocked = resource_blocked or set()
        feasible = []
        for a in range(ACTION_DIM):
            if a in resource_blocked:
                continue
            next_s, _, u = self.pinn.predict(state, a)
            if self.bounds.violation_mask(next_s).any():
                self.metrics.physics_violations += 1
                continue
            if u > self.max_uncertainty:
                continue
            feasible.append(a)
        return feasible if feasible else [0]

    def shield_action(
        self,
        state: np.ndarray,
        proposed_action: int,
        q_values: Optional[np.ndarray] = None,
        resource_blocked: Optional[Set[int]] = None,
    ) -> int:
        self.metrics.proposed_actions += 1
        feasible = self.feasible_actions(state, resource_blocked)
        if int(proposed_action) in feasible:
            self.metrics.policy_agreements += 1
            return int(proposed_action)
        self.metrics.rejected_actions += 1
        if q_values is not None and len(feasible) > 0:
            best = max(feasible, key=lambda a: q_values[a])
        else:
            best = min(feasible)  # conservative: lowest-intensity action
        self.metrics.replacement_actions += 1
        return int(best)


class PINNShieldedPolicy:
    """Wrap any policy with physics-aware shielding."""

    def __init__(self, base_policy: Any, shield: PhysicsAwareShield):
        self.base = base_policy
        self.shield = shield

    def predict(self, state, deterministic=True):
        proposed, _ = self.base.predict(state, deterministic=deterministic)
        clinical = state[-12:] if len(state) > 12 else state
        safe = self.shield.shield_action(clinical, int(proposed))
        return safe, None

    def reset(self):
        if hasattr(self.base, "reset"):
            self.base.reset()
