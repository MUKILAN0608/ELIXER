"""Dynamics-prediction evaluation for ELIXIR-P2B (spec §23).

Multi-step rollout error (1/5/10/20) + scientific consistency (PCE/PhCE/BCE)
for a trained ScientificDynamicsModel, on a trajectory-level held-out test set.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from models import pinn_constraints, phinn_constraints, binn_constraints

ACTION_DIM = 6


def _onehot_seq(actions: np.ndarray) -> "torch.Tensor":
    oh = torch.zeros(len(actions), ACTION_DIM)
    for i, a in enumerate(actions):
        oh[i, int(a)] = 1.0
    return oh


def one_step_metrics(model, states, actions, next_states) -> Dict[str, float]:
    model.eval()
    s = torch.tensor(states, dtype=torch.float32)
    a = _onehot_seq(actions)
    with torch.no_grad():
        pred = model.predict_next(s, a).cpu().numpy()
    err = pred - np.asarray(next_states, dtype=np.float32)
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "pce": pinn_constraints.physics_consistency_error(pred),
        "phce": phinn_constraints.physiological_consistency_error(pred),
        "bce": binn_constraints.biological_consistency_error(pred),
        "physics_violation_rate": pinn_constraints.physics_violation_rate(pred),
    }


def multistep_metrics(model, transitions_by_traj: Dict[int, List[dict]], horizons=(1, 5, 10, 20)) -> Dict[str, dict]:
    """transitions_by_traj: traj_id -> ordered list of {state, action, next_state}."""
    model.eval()
    out: Dict[str, dict] = {}
    for H in horizons:
        errs, drifts, preds_all = [], [], []
        for tid, seq in transitions_by_traj.items():
            if len(seq) < H:
                continue
            for start in range(0, len(seq) - H + 1, max(1, H)):
                window = seq[start:start + H]
                s0 = torch.tensor(window[0]["state"], dtype=torch.float32).unsqueeze(0)
                acts = np.array([w["action"] for w in window])
                act_seq = _onehot_seq(acts).unsqueeze(0)
                with torch.no_grad():
                    roll = model.rollout(s0, act_seq).squeeze(0).cpu().numpy()  # (H,12)
                gt = np.array([w["next_state"] for w in window], dtype=np.float32)
                step_err = np.sqrt(np.mean((roll - gt) ** 2))
                errs.append(step_err)
                drifts.append(float(np.sqrt(np.mean((roll[-1] - gt[-1]) ** 2))))
                preds_all.append(roll)
        if preds_all:
            allp = np.concatenate(preds_all, axis=0)
            out[f"h{H}"] = {
                "rmse": float(np.mean(errs)),
                "rollout_drift": float(np.mean(drifts)),
                "pce": pinn_constraints.physics_consistency_error(allp),
                "phce": phinn_constraints.physiological_consistency_error(allp),
                "bce": binn_constraints.biological_consistency_error(allp),
                "n_windows": len(errs),
            }
        else:
            out[f"h{H}"] = {"rmse": float("nan"), "n_windows": 0}
    return out


def group_by_trajectory(states, actions, next_states, traj_ids) -> Dict[int, List[dict]]:
    grouped: Dict[int, List[dict]] = {}
    for s, a, ns, t in zip(states, actions, next_states, traj_ids):
        grouped.setdefault(int(t), []).append({"state": s, "action": int(a), "next_state": ns})
    return grouped
