import numpy as np

from safety.constraints import safe_action


class RiskController:
	def __init__(self) -> None:
		self.previous_action = None
		self.collapse_threshold_bp = 50.0
		self.collapse_threshold_spo2 = 70.0
		self.warning_bp = 70.0
		self.warning_spo2 = 85.0

	def enforce_safety(self, action, state=None):
		if isinstance(action, (np.ndarray, list, tuple)):
			action = int(np.asarray(action).item())

		if state is None:
			safe = int(np.clip(action, 0, 5))
		else:
			safe = safe_action(action, state, self.previous_action)

		self.previous_action = safe
		return safe

	def evaluate_risk(self, state):
		bp = float(state[0])
		spo2 = float(state[2])
		shock_index = float(state[10]) if len(state) > 10 else float(state[-1])

		risk_penalty = 0.0
		catastrophic = False

		if bp < self.collapse_threshold_bp or spo2 < self.collapse_threshold_spo2:
			risk_penalty -= 150.0
			catastrophic = True

		if bp < self.warning_bp:
			risk_penalty -= 20.0

		if spo2 < self.warning_spo2:
			risk_penalty -= 20.0

		if shock_index > 1.2:
			risk_penalty -= 30.0 * (shock_index ** 2)

		return risk_penalty, catastrophic
