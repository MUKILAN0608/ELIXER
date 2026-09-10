#!/usr/bin/env python3
"""Collect exemplar failure/success trajectories for PINN analysis (Phase 25)."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from config.experiment import ELIXIRConfig
from env.trauma_env import TraumaEnv
from experiments.env_factory import resolve_observation_constraints, resolve_resource_constraints
from pinn.model import ELIXIRPINN
from rl.expert.expert_policy import ExpertPolicy


def _run_episode(env, policy, pinn: ELIXIRPINN, seed: int) -> dict:
    obs, _ = env.reset(seed=seed)
    traj = []
    done = False
    step = 0
    while not done and step < 120:
        action, _ = policy.predict(obs)
        clinical = obs[-12:] if len(obs) > 12 else obs
        pred, var, u = pinn.predict(clinical, int(action))
        next_obs, reward, term, trunc, info = env.step(int(action))
        traj.append({
            "step": step,
            "observation": np.asarray(obs, dtype=float).tolist(),
            "action": int(action),
            "pinn_prediction": pred.tolist(),
            "uncertainty": float(u),
            "reward": float(reward),
            "resource_state": info.get("resource_state", {}),
        })
        obs = next_obs
        done = term or trunc
        step += 1
    return {
        "seed": seed,
        "died": bool(info.get("died", False)),
        "length": step,
        "trajectory": traj,
    }


def main():
    pinn = ELIXIRPINN()
    ckpt = ROOT / "models/pinn/elixir_pinn_residual.pt"
    if ckpt.exists():
        pinn.load(str(ckpt))

    categories = {
        "successful": [1, 2, 3],
        "resource_failure": [10, 11, 12],
        "partial_obs_failure": [20, 21, 22],
        "distribution_shift": [30, 31, 32],
    }

    out = {"timestamp": datetime.now().isoformat(), "episodes": {}}
    policy = ExpertPolicy()

    for cat, seeds in categories.items():
        out["episodes"][cat] = []
        for seed in seeds:
            cfg = ELIXIRConfig(max_steps=120)
            if cat == "resource_failure":
                cfg.resource_regime = "R1"
            elif cat == "partial_obs_failure":
                cfg.observation_availability = 0.5
            elif cat == "distribution_shift":
                cfg.severity = "severe"
            env = TraumaEnv(
                max_steps=120,
                severity=cfg.severity,
                resource_constraints=resolve_resource_constraints(cfg),
                observation_constraints=resolve_observation_constraints(cfg),
            )
            out["episodes"][cat].append(_run_episode(env, policy, pinn, seed))

    out_dir = ROOT / "results" / "pinn"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "failure_trajectories.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[ELIXIR-PINN] Saved {path}")


if __name__ == "__main__":
    main()
