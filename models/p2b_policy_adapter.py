"""P2B policy adapter (spec §15).

Wraps the existing RC-Safe-PPO policy and uses the ScientificDynamicsModel to
reconstruct the physiological state under partial observability before passing
it to the policy. Under full observation the adapter is (near) identity, so
P2B variants collapse to the RC-Safe-PPO baseline — the honest expectation.

The RL policy remains the decision-maker; scientific components only shape the
representation fed to it (no physics shield, no action override).
"""

from __future__ import annotations

from typing import Any, List, Optional

import numpy as np

STATE_DIM = 12
ACTION_DIM = 6
# Derived / low-availability dims (matches config/protocols/main_track.yaml)
DERIVED_DIMS = [7, 9, 10, 11]

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


def _action_onehot(a: int) -> np.ndarray:
    oh = np.zeros(ACTION_DIM, dtype=np.float32)
    oh[int(a)] = 1.0
    return oh


class P2BPolicyAdapter:
    """RC-Safe-PPO + scientific-representation state reconstruction."""

    def __init__(
        self,
        base_policy: Any,
        dynamics_model: Optional[Any] = None,
        observation_availability: float = 1.0,
        reconstruct: bool = True,
    ):
        self.base = base_policy
        self.model = dynamics_model
        self.availability = float(observation_availability)
        self.reconstruct = reconstruct and dynamics_model is not None
        self._prev_state: Optional[np.ndarray] = None
        self._last_action = 0

    def _clinical(self, state: np.ndarray) -> np.ndarray:
        return np.asarray(state[-STATE_DIM:], dtype=np.float32) if len(state) > STATE_DIM else np.asarray(state, dtype=np.float32)

    def _reconstruct_state(self, observed: np.ndarray) -> np.ndarray:
        if not self.reconstruct or self.availability >= 1.0 or torch is None:
            return observed
        if self._prev_state is None:
            return observed
        # model-predicted current state from previous reconstructed state + last action
        s = torch.tensor(self._prev_state, dtype=torch.float32).unsqueeze(0)
        a = torch.tensor(_action_onehot(self._last_action), dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            pred = self.model.predict_next(s, a).squeeze(0).numpy()
        recon = observed.copy()
        # substitute model prediction for low-availability derived dims
        for d in DERIVED_DIMS:
            recon[d] = pred[d]
        return recon

    def predict(self, state, deterministic=True):
        observed = self._clinical(state)
        recon = self._reconstruct_state(observed)
        self._prev_state = recon.copy()
        if len(state) > STATE_DIM:
            augmented = np.asarray(state, dtype=np.float32).copy()
            augmented[-STATE_DIM:] = recon
            action, _ = self.base.predict(augmented, deterministic=deterministic)
        else:
            action, _ = self.base.predict(recon, deterministic=deterministic)
        self._last_action = int(action)
        return int(action), None

    def reset(self):
        self._prev_state = None
        self._last_action = 0
        if hasattr(self.base, "reset"):
            self.base.reset()


def build_p2b_variant(variant: str, base_policy, graph_path: str = "configs/physiological_graph.yaml",
                      checkpoint: Optional[str] = None, observation_availability: float = 1.0):
    """Construct an A-H ablation-ladder policy adapter."""
    from models.scientific_dynamics import P2BComponents, ScientificDynamicsModel

    if variant.upper() == "A" or ScientificDynamicsModel is None:
        return P2BPolicyAdapter(base_policy, None, observation_availability, reconstruct=False)

    comp = P2BComponents.for_variant(variant)
    model = ScientificDynamicsModel(components=comp, graph_path=graph_path,
                                    solver="rk4", gnn_type="gat")
    if checkpoint is not None:
        try:
            import torch
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            model.eval()
        except Exception:
            pass
    return P2BPolicyAdapter(base_policy, model, observation_availability, reconstruct=True)
