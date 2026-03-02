# ============================================================
# safety/constraints.py
# ELIXIR Safety Constraint Engine
# Safe Reinforcement Learning Layer
# ============================================================

import numpy as np


# ------------------------------------------------------------
# ACTION LIMITS
# ------------------------------------------------------------
MIN_ACTION = 0
MAX_ACTION = 5        # matches TraumaEnv action space


# ------------------------------------------------------------
# HARD ACTION CLAMP
# ------------------------------------------------------------
def enforce_limits(action):
    """
    Ensures action stays inside valid discrete range.
    """
    return int(np.clip(action, MIN_ACTION, MAX_ACTION))


# ------------------------------------------------------------
# RATE LIMITING (Prevents aggressive jumps)
# ------------------------------------------------------------
def rate_limit(action, previous_action, max_delta=2):
    """
    Prevents unsafe sudden treatment escalation.
    """

    if previous_action is None:
        return action

    delta = action - previous_action

    if abs(delta) > max_delta:
        action = previous_action + np.sign(delta) * max_delta

    return int(action)


# ------------------------------------------------------------
# PHYSIOLOGICAL SAFETY FILTER
# ------------------------------------------------------------
def physiological_guard(action, state):
    """
    Overrides unsafe treatments based on patient condition.

    state format:
    [BP, HR, SpO2, Lactate, BloodLoss, ...]
    """

    bp = state[0]
    spo2 = state[2]
    lactate = state[3]

    # ----------------------------------------
    # Hypotension safety
    # ----------------------------------------
    if bp < 60:
        # force stabilization actions
        action = max(action, 2)

    # ----------------------------------------
    # Severe hypoxia
    # ----------------------------------------
    if spo2 < 75:
        action = max(action, 3)

    # ----------------------------------------
    # Metabolic crisis
    # ----------------------------------------
    if lactate > 10:
        action = max(action, 4)

    return int(action)


# ------------------------------------------------------------
# FULL SAFETY PIPELINE
# ------------------------------------------------------------
def safe_action(action, state, previous_action=None):
    """
    Complete safety enforcement pipeline.
    """

    action = enforce_limits(action)
    action = rate_limit(action, previous_action)
    action = physiological_guard(action, state)

    return action


# ------------------------------------------------------------
# OPTIONAL: SAFETY PENALTY (for reward shaping)
# ------------------------------------------------------------
def safety_penalty(action, state):
    """
    Returns penalty if unsafe decision attempted.
    """

    bp = state[0]
    spo2 = state[2]

    penalty = 0.0

    if bp < 55 and action < 2:
        penalty -= 5

    if spo2 < 70 and action < 3:
        penalty -= 5

    return penalty