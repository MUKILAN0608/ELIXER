#!/usr/bin/env python3
"""Run full submission hardening pipeline (eval studies + docs + scorecard)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.experiment import ELIXIRConfig
from experiments.hardening import HARDENING_DISPATCH


STUDIES = [
    "fair_rl_baselines",
    "resource_degradation_curve",
    "resource_observation_factorial",
    "safety_stress_enhanced",
    "trajectory_failure_analysis",
]

CONFIG_MAP = {
    "fair_rl_baselines": "config/experiments/fair_rl_baselines.yaml",
    "resource_degradation_curve": "config/experiments/resource_degradation_curve.yaml",
    "resource_observation_factorial": "config/experiments/resource_obs_factorial.yaml",
    "safety_stress_enhanced": "config/experiments/safety_stress_enhanced.yaml",
    "trajectory_failure_analysis": "config/experiments/trajectory_failure_analysis.yaml",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-baselines", action="store_true", help="Train PPO/DQN first (250k steps)")
    parser.add_argument("--skip", nargs="*", default=[], help="Studies to skip")
    parser.add_argument("--timesteps", type=int, default=250_000)
    args = parser.parse_args()

    if args.train_baselines:
        from rl.algorithms.fair_baseline_trainer import (
            ensure_pretrained_registrations,
            train_fair_dqn,
            train_vanilla_ppo,
        )
        ensure_pretrained_registrations()
        train_vanilla_ppo(total_timesteps=args.timesteps, seed=42)
        train_fair_dqn(total_timesteps=args.timesteps, seed=42)

    for study in STUDIES:
        if study in args.skip:
            print(f"[ELIXIR] Skipping {study}")
            continue
        cfg_path = ROOT / CONFIG_MAP[study]
        if not cfg_path.exists():
            print(f"[ELIXIR] Missing config: {cfg_path}")
            continue
        print(f"[ELIXIR] Running {study}...")
        config = ELIXIRConfig.from_yaml(str(cfg_path))
        fn = HARDENING_DISPATCH[study]
        out = fn(config)
        print(f"[ELIXIR] Done: {out.get('output_dir', study)}")

    print("[ELIXIR] Generating hardening scorecard...")
    from publication.generate_hardening_scorecard import main as score_main
    score_main()

    print("[ELIXIR] Regenerating publication pipeline...")
    from publication.generate_results import main as pub_main
    pub_main()

    print("[ELIXIR] Submission hardening complete.")


if __name__ == "__main__":
    main()
