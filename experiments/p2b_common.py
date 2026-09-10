"""Shared helpers for ELIXIR-P2B experiments: config, data, training, provenance."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "p2b"
CKPT_DIR = RESULTS / "checkpoints"

for _d in ["config", "checkpoints", "logs", "metrics", "trajectories", "ablations", "robustness", "statistics"]:
    (RESULTS / _d).mkdir(parents=True, exist_ok=True)


def load_config(path: str = "configs/p2b.yaml") -> dict:
    import yaml
    with open(ROOT / path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]


def prepare_data(cfg: dict, seed: int, resource_regime: Optional[str] = None,
                 severity: Optional[str] = None):
    """Collect transitions and return trajectory-level train/val/test splits."""
    from models.scientific_dynamics import collect_transitions_with_ids, trajectory_split
    n_ep = int(cfg["training"].get("transition_episodes", 80))
    states, actions, next_states, tids = collect_transitions_with_ids(
        n_episodes=n_ep, seed=seed, resource_regime=resource_regime, severity=severity,
    )
    split = cfg["training"].get("split", {"train": 0.6, "val": 0.2})
    tr, va, te = trajectory_split(tids, split.get("train", 0.6), split.get("val", 0.2), seed=seed)
    data = {
        "train": (states[tr], actions[tr], next_states[tr], tids[tr]),
        "val": (states[va], actions[va], next_states[va], tids[va]),
        "test": (states[te], actions[te], next_states[te], tids[te]),
    }
    return data


def train_variant(variant: str, data: dict, cfg: dict, seed: int,
                  epochs: Optional[int] = None, data_fraction: float = 1.0) -> Tuple[Any, Dict[str, Any]]:
    """Train a ScientificDynamicsModel for an A-H variant. Returns (trainer, info)."""
    import torch
    from models.scientific_dynamics import ScientificDynamicsModel, ScientificDynamicsTrainer, P2BComponents

    # Deterministic init/training so dynamics results are reproducible across runs.
    torch.manual_seed(seed)
    np.random.seed(seed)

    comp = P2BComponents.for_variant(variant)
    m = cfg["model"]
    model = ScientificDynamicsModel(
        components=comp,
        gnn_type=m["gnn"]["type"], gnn_hidden=m["gnn"]["hidden_dim"],
        gnn_layers=m["gnn"]["layers"], gnn_heads=m["gnn"].get("heads", 2),
        latent_dim=m["dynamics"].get("latent_dim", 32),
        dyn_hidden=m["dynamics"]["hidden_dim"],
        solver=m["dynamics"].get("solver", "rk4"),
        step_size=m["dynamics"].get("step_size", 0.25),
        graph_path=cfg["graphs"]["physiological"],
    )
    weights = {
        "physics": cfg["weights"]["lambda_physics"],
        "physiology": cfg["weights"]["lambda_physiology"],
        "biology": cfg["weights"]["lambda_biology"],
    }
    trainer = ScientificDynamicsTrainer(model, weights=weights, lr=cfg["training"].get("lr", 1e-3))

    s, a, ns, _ = data["train"]
    n = len(s)
    if data_fraction < 1.0:
        k = max(1, int(n * data_fraction))
        idx = np.random.default_rng(seed).choice(n, k, replace=False)
        s, a, ns = s[idx], a[idx], ns[idx]
        n = k

    ep = epochs or int(cfg["training"].get("epochs", 60))
    bs = int(cfg["training"].get("batch_size", 64))
    t0 = time.time()
    history = []
    rng = np.random.default_rng(seed)
    for e in range(ep):
        perm = rng.permutation(n)
        losses = []
        for start in range(0, n, bs):
            bidx = perm[start:start + bs]
            metrics = trainer.train_step(s[bidx], a[bidx], ns[bidx])
            losses.append(metrics["total"])
        history.append(float(np.mean(losses)) if losses else float("nan"))
    runtime = time.time() - t0

    vs, va_, vns, _ = data["val"]
    val_metrics = trainer.evaluate_rmse(vs, va_, vns) if len(vs) else {}
    info = {
        "variant": variant,
        "epochs": ep,
        "n_train": int(n),
        "data_fraction": data_fraction,
        "runtime_seconds": runtime,
        "final_train_loss": history[-1] if history else None,
        "val_metrics": val_metrics,
        "parameters": int(sum(p.numel() for p in model.parameters())),
    }
    return trainer, info


def inference_latency(trainer, n: int = 200) -> float:
    """Mean per-sample inference latency (ms) for the dynamics model."""
    import torch
    s = torch.randn(n, 12); a = torch.zeros(n, 6); a[:, 0] = 1
    t0 = time.time()
    with torch.no_grad():
        trainer.model.predict_next(s, a)
    return (time.time() - t0) / n * 1000.0


def save_json(rel_path: str, payload: Any) -> None:
    path = RESULTS / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def append_registry(entry: dict) -> None:
    reg = RESULTS / "experiment_registry.json"
    data = json.loads(reg.read_text()) if reg.exists() else []
    data.append(entry)
    reg.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def provenance_entry(cfg: dict, extra: dict) -> dict:
    base = {
        "timestamp": datetime.now().isoformat(),
        "git_commit": git_commit(),
        "config_hash": config_hash(cfg),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    try:
        import torch
        base["torch"] = torch.__version__
        from models.neural_ode import torchdiffeq_available
        base["torchdiffeq"] = torchdiffeq_available()
    except Exception:
        pass
    base.update(extra)
    return base


def write_provenance(entries: List[dict]) -> None:
    path = RESULTS / "RESULT_PROVENANCE.json"
    data = json.loads(path.read_text()) if path.exists() else []
    data.extend(entries)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
