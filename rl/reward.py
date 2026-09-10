# ============================================================
# ELIXIR ULTRA REWARD ENGINE
# rl/reward.py
# Distributional + Risk-Sensitive + Meta-Adaptive Reward
# ============================================================

import numpy as np


# ------------------------------------------------------------
# Utility Functions
# ------------------------------------------------------------

def gaussian_score(x, target, tolerance):
    return np.exp(-((x - target) ** 2) / (2 * tolerance ** 2))


def cvar_penalty(risk, alpha=0.85):
    """
    CVaR-style penalty for extreme mortality risk.
    """
    if risk > alpha:
        return -(risk - alpha) * 25.0
    return 0.0


def survival_distribution_targets(mortality_risk, num_atoms=51):
    """
    Creates categorical distribution over survival probability.
    Used for Distributional RL methods (C51, QR-DQN, etc.)
    """
    survival_prob = 1.0 - mortality_risk
    support = np.linspace(0.0, 1.0, num_atoms)

    distribution = np.exp(-((support - survival_prob) ** 2) / 0.02)
    distribution /= np.sum(distribution)

    return support, distribution


# ------------------------------------------------------------
# MAIN REWARD FUNCTION
# ------------------------------------------------------------

def compute_reward(
    state,
    action=None,
    step=None,
    max_steps=120,
    patient_params=None,
    mode: str = "full",
):
    """
    State format (12D):
    [0] BP
    [1] HR
    [2] SpO2
    [3] Lactate
    [4] BloodLoss
    [5] GCS
    [6] UrineOutput
    [7] OrganStress
    [8] Reserve
    [9] Microcirculation
    [10] ShockIndex
    [11] MortalityRisk
    """

    bp, hr, spo2, lactate, blood_loss, gcs, urine, \
    organ_stress, reserve, micro, shock, mortality = state

    # =====================================================
    # META-ADAPTIVE WEIGHT SCALING
    # =====================================================

    hemo_weight = 2.5
    oxygen_weight = 2.0
    organ_weight = 4.0
    risk_weight = 22.0

    if patient_params is not None:

        age = patient_params.get("age", 50)
        trauma = patient_params.get("trauma_severity", 0.5)

        # Elderly → more conservative / safety-focused
        if age > 65:
            risk_weight *= 1.5
            organ_weight *= 1.3

        # Severe trauma → prioritize stabilization
        if trauma > 0.8:
            hemo_weight *= 1.4
            organ_weight *= 1.4

    # =====================================================
    # 1️⃣ Hemodynamic Stability
    # =====================================================
    bp_score = gaussian_score(bp, 110, 15)
    hr_score = gaussian_score(hr, 80, 20)
    hemo_reward = hemo_weight * (bp_score + hr_score)

    # =====================================================
    # 2️⃣ Oxygenation & Perfusion
    # =====================================================
    spo2_score = gaussian_score(spo2, 95, 5)
    oxygen_reward = oxygen_weight * spo2_score
    perfusion_reward = 1.5 * micro

    # =====================================================
    # 3️⃣ Metabolic Stability
    # =====================================================
    lactate_penalty = -0.7 * lactate
    shock_penalty = -3.0 * shock

    # =====================================================
    # 4️⃣ Organ Protection
    # =====================================================
    organ_penalty = -organ_weight * organ_stress
    reserve_bonus = 2.5 * reserve
    gcs_bonus = 0.5 * (gcs / 15)
    urine_bonus = 0.01 * urine

    # =====================================================
    # 5️⃣ Bleeding Control
    # =====================================================
    bleeding_penalty = -0.4 * blood_loss

    # =====================================================
    # 6️⃣ Mortality Risk
    # =====================================================
    mortality_penalty = -risk_weight * mortality
    extreme_risk_penalty = cvar_penalty(mortality)

    # =====================================================
    # 7️⃣ Safety Constraints
    # =====================================================
    safety_penalty = 0.0

    if bp < 60:
        safety_penalty -= 10
    if spo2 < 75:
        safety_penalty -= 10
    if lactate > 10:
        safety_penalty -= 5

    # =====================================================
    # 8️⃣ Long-Term Survival Shaping
    # =====================================================
    survival_bonus = 0.0

    if mortality < 0.3:
        survival_bonus += 5.0
    if mortality < 0.15:
        survival_bonus += 5.0

    if step is not None and max_steps is not None:
        survival_bonus += (step / max_steps) * 4.0

    # =====================================================
    # 9️⃣ Intervention Penalty (Optional)
    # =====================================================
    intervention_penalty = 0.0

    if action is not None:
        if action in [4, 5] and mortality > 0.5:
            intervention_penalty -= 0.5
        elif action in [4, 5]:
            intervention_penalty -= 1.5

    # =====================================================
    # TOTAL REWARD
    # =====================================================
    reward = (
        hemo_reward +
        oxygen_reward +
        perfusion_reward +
        lactate_penalty +
        shock_penalty +
        organ_penalty +
        reserve_bonus +
        gcs_bonus +
        urine_bonus +
        bleeding_penalty +
        mortality_penalty +
        extreme_risk_penalty +
        safety_penalty +
        survival_bonus +
        intervention_penalty
    )

    if mode == "survival_only":
        reward = mortality_penalty + extreme_risk_penalty + survival_bonus
        if step is not None and max_steps is not None:
            reward += (step / max_steps) * 2.0
    elif mode == "sparse":
        reward = mortality_penalty + extreme_risk_penalty
        if mortality < 0.2:
            reward += 10.0
    elif mode == "no_shaping":
        reward = mortality_penalty + extreme_risk_penalty + safety_penalty

    reward = np.clip(reward, -75, 75)

    # =====================================================
    # DISTRIBUTIONAL RL OUTPUT
    # =====================================================
    support, survival_dist = survival_distribution_targets(mortality)

    return float(reward), survival_dist


def compute_reward_decomposition(
    state,
    action=None,
    step=None,
    max_steps=120,
    patient_params=None,
) -> dict:
    """Return per-component reward breakdown for ablation analysis."""
    _, _ = compute_reward(
        state, action=action, step=step, max_steps=max_steps,
        patient_params=patient_params, mode="full",
    )
    bp, hr, spo2, lactate, blood_loss, gcs, urine, \
        organ_stress, reserve, micro, shock, mortality = state

    hemo_weight, oxygen_weight, organ_weight, risk_weight = 2.5, 2.0, 4.0, 22.0
    if patient_params:
        age = patient_params.get("age", 50)
        trauma = patient_params.get("trauma_severity", 0.5)
        if age > 65:
            risk_weight *= 1.5
            organ_weight *= 1.3
        if trauma > 0.8:
            hemo_weight *= 1.4
            organ_weight *= 1.4

    components = {
        "hemodynamic": hemo_weight * (gaussian_score(bp, 110, 15) + gaussian_score(hr, 80, 20)),
        "oxygenation": oxygen_weight * gaussian_score(spo2, 95, 5) + 1.5 * micro,
        "metabolic": -0.7 * lactate - 3.0 * shock,
        "organ": -organ_weight * organ_stress + 2.5 * reserve + 0.5 * (gcs / 15) + 0.01 * urine,
        "bleeding": -0.4 * blood_loss,
        "mortality_risk": -risk_weight * mortality + cvar_penalty(mortality),
        "survival_shaping": 0.0,
    }
    if mortality < 0.3:
        components["survival_shaping"] += 5.0
    if mortality < 0.15:
        components["survival_shaping"] += 5.0
    if step is not None and max_steps is not None:
        components["survival_shaping"] += (step / max_steps) * 4.0
    components["total"] = float(sum(components.values()))
    return components