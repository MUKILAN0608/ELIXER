"""Submission hardening studies for NeurIPS evidence gaps."""

from experiments.hardening.fair_baselines_eval import run_fair_rl_baselines_eval
from experiments.hardening.resource_degradation import run_resource_degradation_curve
from experiments.hardening.factorial import run_resource_observation_factorial
from experiments.hardening.safety_stress_enhanced import run_enhanced_safety_stress_test
from experiments.hardening.trajectory_failure import run_trajectory_failure_analysis

HARDENING_DISPATCH = {
    "fair_rl_baselines": run_fair_rl_baselines_eval,
    "resource_degradation_curve": run_resource_degradation_curve,
    "resource_observation_factorial": run_resource_observation_factorial,
    "safety_stress_enhanced": run_enhanced_safety_stress_test,
    "trajectory_failure_analysis": run_trajectory_failure_analysis,
}
