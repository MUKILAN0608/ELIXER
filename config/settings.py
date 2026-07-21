# ============================================================
# ELIXIR v3 - GLOBAL SETTINGS
# Digital Twin Trauma RL Configuration
# ============================================================

import numpy as np

# ============================================================
# ENVIRONMENT SETTINGS
# ============================================================

ENV_NAME = "ELIXIR-DigitalTwin-v3"

STATE_SIZE = 12          # Runtime observation dimension
OBSERVATION_DIM = 12
ACTION_DIM = 6
MAX_TIME = 120

RANDOM_SEED = 42

# ============================================================
# PHYSIOLOGICAL TARGETS
# ============================================================

TARGETS = {
    "systolic_bp": 110,
    "map": 75,
    "spo2": 95,
    "heart_rate": 80,
    "lactate": 2.0,
}

NORMAL_RANGES = {
    "bp": (90, 130),
    "hr": (60, 120),
    "spo2": (92, 100),
    "lactate": (0.5, 2.0),
}

# ============================================================
# ACTION LIMITS (CLINICAL SAFETY)
# ============================================================

ACTION_LIMITS = {
    "fluid_min": 0,
    "fluid_max": 1500,
    "vaso_min": 0.0,
    "vaso_max": 0.5,
    "blood_min": 0,
    "blood_max": 4,
    "fio2_min": 21,
    "fio2_max": 100,
    "vent_min": 0,
    "vent_max": 3,
}

# ============================================================
# PHARMACODYNAMIC DELAYS
# ============================================================

PHARMACO_DELAY = {
    "fluid": 1,
    "vaso": 2,
    "blood": 3,
}

# ============================================================
# PHYSIOLOGY MODEL PARAMETERS
# ============================================================

PHYSIOLOGY = {
    "fluid_bp_gain": 0.02,
    "vaso_bp_gain": 22.0,
    "blood_bp_gain": 14.0,
    "organ_stress_impact": 5.0,
    "lactate_increase": 0.1,
    "lactate_recovery": 0.02,
    "reserve_decay": 0.004,
    "microcirculation_decay": 0.015,
}

# ============================================================
# STOCHASTICITY
# ============================================================

NOISE = {
    "state_noise": 0.05,
    "hr_noise": 1.0,
    "lactate_noise": 0.05,
}

# ============================================================
# MORTALITY MODEL
# ============================================================

MORTALITY = {
    "lactate_weight": 0.04,
    "bp_weight": 0.03,
    "organ_stress_weight": 2.0,
    "termination_threshold": 0.85,
}

# ============================================================
# REWARD FUNCTION WEIGHTS
# ============================================================

REWARD_WEIGHTS = {
    "stability": 2.0,
    "oxygenation": 1.0,
    "treatment_penalty": 1.0,
    "mortality_penalty": 5.0,
    "death_penalty": 50.0,
}

# ============================================================
# HIDDEN DIGITAL TWIN PARAMETERS
# ============================================================

HIDDEN_STATE = {
    "initial_reserve": 1.0,
    "initial_microcirculation": 1.0,
    "initial_organ_stress": 0.0,
}

# ============================================================
# TRAINING SETTINGS
# ============================================================

TRAINING = {
    "algorithm": "adaptive_safe_ppo",
    "learning_rate": 3e-4,
    "gamma": 0.99,
    "batch_size": 256,
    "total_timesteps": 200_000,
    "policy": "MlpPolicy",
}

# ============================================================
# CURRICULUM LEARNING
# ============================================================

SEVERITY_LEVELS = {
    "mild": 0.2,
    "moderate": 0.5,
    "severe": 0.8,
    "critical": 1.0,
}

CURRICULUM_ORDER = ["mild", "moderate", "severe", "critical"]

# ============================================================
# LOGGING
# ============================================================

LOGGING = {
    "log_interval": 10,
    "save_model_every": 50000,
    "model_dir": "models/",
    "log_dir": "logs/",
    "use_tensorboard": True,
    "use_wandb": False,
}

# ============================================================
# UTILITY
# ============================================================

def set_global_seed(seed=RANDOM_SEED):
    """Set reproducibility across all random sources."""
    from reproducibility.seed import set_global_seed as _set
    return _set(seed=seed)
