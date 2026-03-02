# ============================================================
# ELIXIR ULTRA DIGITAL TWIN PHYSIOLOGY ENGINE
# simulator/physiology.py
# Single-file Multi-Organ Medical Simulator
# ============================================================

import numpy as np


# ============================================================
# UTILITIES
# ============================================================

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def noise(scale):
    return np.random.normal(0, scale)


# ============================================================
# DRUG DELAY BUFFER (Pharmacokinetics)
# ============================================================

class DrugBuffer:
    def __init__(self, delay):
        self.buffer = [0.0] * delay

    def push(self, value):
        self.buffer.append(value)
        return self.buffer.pop(0)


# ============================================================
# INITIAL STATE GENERATOR
# ============================================================

def initialize_patient():
    return {
        "bp": np.random.uniform(80, 100),
        "hr": np.random.uniform(90, 120),
        "spo2": np.random.uniform(88, 96),
        "lactate": np.random.uniform(3, 6),
        "gcs": np.random.uniform(10, 15),
        "urine_output": 40.0,
        "blood_loss": 1.0,

        # hidden states
        "organ_stress": 0.2,
        "reserve": 1.0,
        "microcirculation": 1.0,
        "mortality_risk": 0.0
    }


# ============================================================
# BUFFER INITIALIZATION
# ============================================================

def initialize_buffers():
    return {
        "fluid": DrugBuffer(delay=1),
        "vaso": DrugBuffer(delay=2),
        "blood": DrugBuffer(delay=3),
    }


# ============================================================
# MAIN DIGITAL TWIN UPDATE
# ============================================================

def update_patient(state, action, buffers, patient_profile):
    """
    Multi-organ physiological simulation step.
    """

    # -----------------------------
    # Unpack state
    # -----------------------------
    bp = state["bp"]
    hr = state["hr"]
    spo2 = state["spo2"]
    lactate = state["lactate"]
    gcs = state["gcs"]
    urine = state["urine_output"]
    blood_loss = state["blood_loss"]
    organ_stress = state["organ_stress"]
    reserve = state["reserve"]
    micro = state["microcirculation"]

    trauma = patient_profile["trauma_severity"]

    # -----------------------------
    # Delayed treatment effects
    # -----------------------------
    fluid = buffers["fluid"].push(action["fluid"])
    vaso = buffers["vaso"].push(action["vaso"])
    blood = buffers["blood"].push(action["transfusion"])
    fio2 = action["fio2"]

    # =====================================================
    # 1️⃣ HEMORRHAGE MODEL
    # =====================================================
    bleed_rate = np.random.uniform(0.3, 1.0) * trauma
    blood_loss += bleed_rate * (1 + organ_stress)

    # =====================================================
    # 2️⃣ CARDIOVASCULAR SYSTEM
    # =====================================================
    bp += (
        0.02 * fluid
        + 22 * vaso
        + 14 * blood
        - 0.9 * blood_loss
        - 5 * organ_stress
        + noise(1.5)
    )

    hr += (
        0.6 * blood_loss
        - 0.2 * fluid
        + noise(1.0)
    )

    # =====================================================
    # 3️⃣ OXYGEN DELIVERY MODEL (DO2)
    # =====================================================
    hemoglobin = 8 + 1.5 * blood
    cardiac_output = (hr * bp) / 1000

    oxygen_delivery = cardiac_output * hemoglobin * (spo2 / 100)
    hypoxia = sigmoid(8 - oxygen_delivery)

    # =====================================================
    # 4️⃣ LUNG SYSTEM
    # =====================================================
    spo2 += (
        0.15 * fio2
        - 0.35 * blood_loss
        - 3 * organ_stress
        + noise(0.4)
    )

    # =====================================================
    # 5️⃣ METABOLIC SHOCK
    # =====================================================
    shock_index = sigmoid((90 - bp) / 12)

    lactate += (
        0.1 * shock_index
        + 0.05 * hypoxia
        - 0.02 * fluid
        - 0.03 * blood
        + noise(0.02)
    )

    # =====================================================
    # 6️⃣ BRAIN PERFUSION (GCS)
    # =====================================================
    perfusion = (bp / 120) * (spo2 / 100)
    gcs += 2 * (perfusion - 0.7)

    # =====================================================
    # 7️⃣ KIDNEY PERFUSION
    # =====================================================
    urine += 5 * (bp / 100 - 0.8) - 0.5 * lactate

    # =====================================================
    # 8️⃣ MICRO-CIRCULATION FAILURE
    # =====================================================
    micro -= 0.015 * vaso
    micro -= 0.01 * shock_index
    micro = np.clip(micro, 0, 1)

    # =====================================================
    # 9️⃣ ORGAN FAILURE CASCADE
    # =====================================================
    organ_stress += (
        0.03 * shock_index
        + 0.02 * hypoxia
        - 0.015 * blood
    )
    organ_stress = max(0, organ_stress)

    # =====================================================
    # 🔟 RESERVE DEPLETION
    # =====================================================
    reserve -= 0.004 * shock_index
    reserve -= 0.002 * organ_stress
    reserve = np.clip(reserve, 0, 1)

    # =====================================================
    # MORTALITY MODEL
    # =====================================================
    mortality_risk = sigmoid(
        0.05 * lactate +
        0.04 * (100 - bp) +
        3 * organ_stress +
        2 * (1 - reserve)
    )

    # =====================================================
    # SAFETY LIMITS
    # =====================================================
    bp = np.clip(bp, 35, 170)
    hr = np.clip(hr, 30, 200)
    spo2 = np.clip(spo2, 60, 100)
    lactate = np.clip(lactate, 0.5, 20)
    gcs = np.clip(gcs, 3, 15)
    urine = np.clip(urine, 0, 200)

    # =====================================================
    # SAVE BACK
    # =====================================================
    state.update({
        "bp": bp,
        "hr": hr,
        "spo2": spo2,
        "lactate": lactate,
        "gcs": gcs,
        "urine_output": urine,
        "blood_loss": blood_loss,
        "organ_stress": organ_stress,
        "reserve": reserve,
        "microcirculation": micro,
        "mortality_risk": mortality_risk,
    })

    return state