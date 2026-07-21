"""Experiment tracking with TensorBoard and optional W&B support."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


def _wandb_enabled(requested: bool) -> bool:
    """Enable W&B if requested and API key is available."""
    if not requested:
        return os.environ.get("ELIXIR_USE_WANDB", "").lower() in ("1", "true", "yes")
    return True


def _wandb_config() -> Dict[str, Any]:
    cfg = {"project": os.environ.get("WANDB_PROJECT", "elixir")}
    entity = os.environ.get("WANDB_ENTITY")
    if entity:
        cfg["entity"] = entity
    return cfg


@dataclass
class ExperimentConfig:
    name: str = "elixir_experiment"
    algorithm: str = "PPO"
    seed: int = 42
    total_timesteps: int = 200_000
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    ablation_flags: Dict[str, bool] = field(default_factory=dict)
    tags: list = field(default_factory=list)


class ExperimentTracker:
    """Unified experiment logging with versioning and checkpoint metadata."""

    def __init__(
        self,
        config: ExperimentConfig,
        log_dir: str = "logs/experiments",
        use_tensorboard: bool = True,
        use_wandb: bool = False,
    ):
        self.config = config
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = Path(log_dir) / f"{config.name}_{self.run_id}"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self._tb_writer = None
        self._wandb_run = None
        self._step = 0
        self.wandb_active = False

        self._save_config_snapshot()

        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self._tb_writer = SummaryWriter(log_dir=str(self.run_dir / "tensorboard"))
            except ImportError:
                pass

        if _wandb_enabled(use_wandb):
            try:
                import wandb
                wb_cfg = _wandb_config()
                self._wandb_run = wandb.init(
                    project=wb_cfg["project"],
                    entity=wb_cfg.get("entity"),
                    name=f"{config.name}_{self.run_id}",
                    config=asdict(config),
                    dir=str(self.run_dir),
                    tags=config.tags or ["elixir"],
                    reinit=True,
                )
                self.wandb_active = True
            except ImportError:
                print("[ELIXIR] wandb not installed. pip install wandb")
            except Exception as exc:
                print(f"[ELIXIR] W&B init skipped: {exc}")

    def _save_config_snapshot(self) -> None:
        snapshot = {
            "run_id": self.run_id,
            "timestamp": datetime.now().isoformat(),
            **asdict(self.config),
        }
        with open(self.run_dir / "config_snapshot.json", "w", encoding="utf-8") as f:
            json.dump(snapshot, f, indent=2)

    def log_scalar(self, tag: str, value: float, step: Optional[int] = None) -> None:
        step = step if step is not None else self._step
        if self._tb_writer:
            self._tb_writer.add_scalar(tag, value, step)
        if self._wandb_run:
            import wandb
            wandb.log({tag: value}, step=step)

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        step = step if step is not None else self._step
        for k, v in metrics.items():
            self.log_scalar(k, v, step)
        self._step = step + 1

    def save_checkpoint_meta(self, checkpoint_path: str, metrics: Dict) -> None:
        meta = {
            "checkpoint": checkpoint_path,
            "run_id": self.run_id,
            "metrics": metrics,
            "config": asdict(self.config),
        }
        meta_path = self.run_dir / "checkpoints" / f"{Path(checkpoint_path).stem}_meta.json"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    def close(self) -> None:
        if self._tb_writer:
            self._tb_writer.close()
        if self._wandb_run:
            import wandb
            wandb.finish()
