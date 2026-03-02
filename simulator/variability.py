# ============================================================
# ELIXIR PATIENT VARIABILITY ENGINE
# simulator/variability.py
# Synthetic ICU Population Generator
# ============================================================

import numpy as np


def patient_parameters():
    """
    Generates a physiologically diverse digital twin patient.

    Returns
    -------
    dict : Patient phenotype parameters
    """

    # --------------------------------------------
    # Demographics
    # --------------------------------------------
    age = np.random.uniform(18, 85)

    age_factor = 1.0 + (age - 50) / 100
    age_factor = np.clip(age_factor, 0.7, 1.5)

    # --------------------------------------------
    # Cardiovascular Characteristics
    # --------------------------------------------
    vascular_resistance = np.random.uniform(0.8, 1.3)
    cardiac_reserve = np.random.uniform(0.6, 1.2)
    autonomic_response = np.random.uniform(0.7, 1.4)

    # --------------------------------------------
    # Hematologic & Bleeding Profile
    # --------------------------------------------
    bleeding_rate = np.random.uniform(0.7, 1.6)
    coagulation_efficiency = np.random.uniform(0.6, 1.3)

    # --------------------------------------------
    # Drug Sensitivities
    # --------------------------------------------
    fluid_sensitivity = np.random.uniform(0.8, 1.3)
    vasopressor_sensitivity = np.random.uniform(0.7, 1.5)
    transfusion_efficiency = np.random.uniform(0.8, 1.4)

    # --------------------------------------------
    # Respiratory Profile
    # --------------------------------------------
    oxygen_extraction_efficiency = np.random.uniform(0.7, 1.3)
    lung_resilience = np.random.uniform(0.6, 1.2)

    # --------------------------------------------
    # Metabolic / Shock Tolerance
    # --------------------------------------------
    shock_tolerance = np.random.uniform(0.6, 1.4)
    lactate_clearance_rate = np.random.uniform(0.7, 1.3)

    # --------------------------------------------
    # Organ Failure Susceptibility
    # --------------------------------------------
    organ_resilience = np.random.uniform(0.6, 1.4)
    inflammatory_tendency = np.random.uniform(0.7, 1.5)

    # --------------------------------------------
    # Trauma Severity
    # --------------------------------------------
    trauma_severity = np.random.uniform(0.3, 1.0)

    return {
        # Demographics
        "age": age,
        "age_factor": age_factor,

        # Cardiovascular
        "vascular_resistance": vascular_resistance,
        "cardiac_reserve": cardiac_reserve,
        "autonomic_response": autonomic_response,

        # Bleeding
        "bleeding_rate": bleeding_rate,
        "coagulation_efficiency": coagulation_efficiency,

        # Drug Sensitivity
        "fluid_sensitivity": fluid_sensitivity,
        "vasopressor_sensitivity": vasopressor_sensitivity,
        "transfusion_efficiency": transfusion_efficiency,

        # Respiratory
        "oxygen_extraction_efficiency": oxygen_extraction_efficiency,
        "lung_resilience": lung_resilience,

        # Metabolic
        "shock_tolerance": shock_tolerance,
        "lactate_clearance_rate": lactate_clearance_rate,

        # Organ health
        "organ_resilience": organ_resilience,
        "inflammatory_tendency": inflammatory_tendency,

        # Trauma
        "trauma_severity": trauma_severity,
    }