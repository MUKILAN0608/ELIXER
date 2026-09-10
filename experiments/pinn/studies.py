"""ELIXIR-PINN study runners registered in STUDY_DISPATCH."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[2]

from config.experiment import ELIXIRConfig
from experiments.study_utils import experiment_output_dir, save_study_artifacts


def _run_script(rel_path: str, *args: str) -> int:
    cmd = [sys.executable, str(ROOT / rel_path), *args]
    return subprocess.call(cmd, cwd=str(ROOT))


def run_pinn_train(config: ELIXIRConfig) -> Dict[str, Any]:
    hp = config.hyperparameters
    epochs = int(hp.get("pinn_epochs", 100))
    episodes = int(hp.get("pinn_episodes", 100))
    lr = float(hp.get("pinn_lr", 1e-3))
    batch = int(hp.get("pinn_batch_size", 64))
    seed = int(config.seed)
    out = config.logging.get("pinn_checkpoint", "models/pinn/elixir_pinn_residual.pt")
    rc = _run_script(
        "experiments/pinn/train_pinn.py",
        "--epochs", str(epochs),
        "--episodes", str(episodes),
        "--lr", str(lr),
        "--batch-size", str(batch),
        "--seed", str(seed),
        "--output", out,
    )
    output_dir = experiment_output_dir(config, "pinn_train")
    meta = {"exit_code": rc, "checkpoint": out}
    if (ROOT / "results/pinn/train_metadata.json").exists():
        meta["train_metadata"] = json.loads((ROOT / "results/pinn/train_metadata.json").read_text())
    save_study_artifacts(output_dir, config, {"summary": meta})
    return {"output_dir": str(output_dir), "exit_code": rc}


def run_pinn_physics_validation(config: ELIXIRConfig) -> Dict[str, Any]:
    ckpt = config.logging.get("pinn_checkpoint", "models/pinn/elixir_pinn_residual.pt")
    rc = _run_script("experiments/pinn/evaluate_pinn.py", "--checkpoint", ckpt)
    output_dir = experiment_output_dir(config, "pinn_physics_validation")
    summary = {}
    val_path = ROOT / "results/pinn/physics_validation.json"
    if val_path.exists():
        summary = json.loads(val_path.read_text())
    save_study_artifacts(output_dir, config, {"summary": summary})
    return {"output_dir": str(output_dir), "exit_code": rc, "validation": summary}


def run_pinn_physics_ablation(config: ELIXIRConfig) -> Dict[str, Any]:
    ckpt = config.logging.get("pinn_checkpoint", "models/pinn/elixir_pinn_residual.pt")
    rc = _run_script("experiments/pinn/run_ablation.py", "--checkpoint", ckpt)
    output_dir = experiment_output_dir(config, "pinn_physics_ablation")
    summary = {}
    ab_path = ROOT / "results/pinn/physics_ablation.json"
    if ab_path.exists():
        summary = json.loads(ab_path.read_text())
    save_study_artifacts(output_dir, config, {"summary": summary})
    return {"output_dir": str(output_dir), "exit_code": rc}


def run_elixir_pinn_benchmark(config: ELIXIRConfig) -> Dict[str, Any]:
    from experiments.pinn.run_elixir_pinn_benchmark import run_elixir_pinn_benchmark as _bench
    return _bench(config)


def run_pinn_robustness(config: ELIXERConfig) -> Dict[str, Any]:
    cfg_path = config.logging.get("robustness_config", "config/elixir_pinn/pinn_robustness.yaml")
    rc = _run_script("experiments/pinn/run_robustness.py", "--config", cfg_path)
    output_dir = experiment_output_dir(config, "pinn_robustness")
    summary = {}
    rob_path = ROOT / "results/pinn/robustness.json"
    if rob_path.exists():
        summary = json.loads(rob_path.read_text())
    save_study_artifacts(output_dir, config, {"summary": summary})
    return {"output_dir": str(output_dir), "exit_code": rc}


def run_pinn_failure_trajectories(config: ELIXIRConfig) -> Dict[str, Any]:
    rc = _run_script("experiments/pinn/collect_failure_trajectories.py")
    output_dir = experiment_output_dir(config, "pinn_failure_trajectories")
    summary = {}
    path = ROOT / "results/pinn/failure_trajectories.json"
    if path.exists():
        summary = {"path": str(path), "categories": list(json.loads(path.read_text()).get("episodes", {}).keys())}
    save_study_artifacts(output_dir, config, {"summary": summary})
    return {"output_dir": str(output_dir), "exit_code": rc}


def run_elixir_pinn_pipeline(config: ELIXIRConfig) -> Dict[str, Any]:
    """Full PINN pipeline: train → validate → ablate → benchmark → robustness."""
    steps = [
        ("train", run_pinn_train),
        ("physics_validation", run_pinn_physics_validation),
        ("physics_ablation", run_pinn_physics_ablation),
        ("failure_trajectories", run_pinn_failure_trajectories),
        ("benchmark", run_elixir_pinn_benchmark),
        ("robustness", run_pinn_robustness),
    ]
    results = {}
    for name, fn in steps:
        results[name] = fn(config)
    output_dir = experiment_output_dir(config, "elixir_pinn_pipeline")
    save_study_artifacts(output_dir, config, {"summary": results})
    _update_pinn_registry(config, results)
    return {"output_dir": str(output_dir), "steps": results}


def _update_pinn_registry(config: ELIXIRConfig, results: Dict[str, Any]) -> None:
    reg_path = ROOT / "results/pinn_experiment_registry.json"
    registry = []
    if reg_path.exists():
        registry = json.loads(reg_path.read_text())
    registry.append({
        "timestamp": datetime.now().isoformat(),
        "experiment_type": config.experiment_type,
        "seed": config.seed,
        "config": config.to_dict(),
        "results": {k: v.get("output_dir") for k, v in results.items()},
    })
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    reg_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")


PINN_DISPATCH = {
    "pinn_train": run_pinn_train,
    "pinn_physics_validation": run_pinn_physics_validation,
    "pinn_physics_ablation": run_pinn_physics_ablation,
    "pinn_failure_trajectories": run_pinn_failure_trajectories,
    "elixir_pinn_benchmark": run_elixir_pinn_benchmark,
    "pinn_robustness": run_pinn_robustness,
    "elixir_pinn_pipeline": run_elixir_pinn_pipeline,
}
