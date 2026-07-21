import numpy as np

from safety.constraints import safe_action
from safety.hierarchical import HierarchicalSafetyController


class RiskController:
    """
    Backward-compatible risk controller.
    Delegates to HierarchicalSafetyController when use_hierarchical=True.
    """

    def __init__(self, use_hierarchical: bool = True) -> None:
        self.use_hierarchical = use_hierarchical
        self._hierarchical = HierarchicalSafetyController()
        self.previous_action = None
        self.collapse_threshold_bp = 50.0
        self.collapse_threshold_spo2 = 70.0
        self.warning_bp = 70.0
        self.warning_spo2 = 85.0

    def reset(self) -> None:
        self._hierarchical.reset()
        self.previous_action = None

    def enforce_safety(self, action, state=None):
        if isinstance(action, (np.ndarray, list, tuple)):
            action = int(np.asarray(action).item())

        if self.use_hierarchical and state is not None:
            safe, info = self._hierarchical.enforce_safety(action, state)
            self.previous_action = safe
            return safe

        if state is None:
            safe = int(np.clip(action, 0, 5))
        else:
            safe = safe_action(action, state, self.previous_action)

        self.previous_action = safe
        return safe

    def enforce_safety_with_info(self, action, state=None):
        """Extended API returning safety metadata."""
        if isinstance(action, (np.ndarray, list, tuple)):
            action = int(np.asarray(action).item())
        if state is not None and self.use_hierarchical:
            return self._hierarchical.enforce_safety(action, state)
        safe = self.enforce_safety(action, state)
        return safe, {"penalty": 0.0, "interventions": []}

    def evaluate_risk(self, state):
        return self._hierarchical.evaluate_risk(state)

    @property
    def intervention_log(self):
        return self._hierarchical.intervention_log
