"""
Fair RL baseline training — matched environment-step budget and hyperparameters.

Trains vanilla PPO and DQN on SafeTraumaEnv (12-dim clinical obs, Discrete(6)).
SAC is excluded: SB3 SAC requires continuous action spaces.

Safe PPO and RC-Safe-PPO use existing training pipelines; this module registers
their checkpoints in the fair-baseline manifest.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# Matched to RC-Safe-PPO / main_track training (config/train_main_track.yaml)
FAIR_HYPERPARAMS = {
    "learning_rate": 3e-4,
    "gamma": 0.99,
    "n_steps": 2048,
    "batch_size": 64,
}

CANONICAL_TIMESTEPS = 250_000
CANONICAL_SEEDS = [42, 123, 2026, 3407, 7777]


@dataclass
class BaselineTrainingRecord:
    policy_id: str
    algorithm: str
    seed: int
    total_timesteps: int
    checkpoint: str
    config: Dict[str, Any]
    runtime_seconds: float
    timestamp: str
    observation_dim: int
    action_space: str
    use_safety_in_training: bool
    resource_curriculum: Optional[str]
    notes: str = ""


def _make_training_env(seed: int):
    from rl.algorithms.adaptive_safe_ppo import SafeTraumaEnv

    return SafeTraumaEnv(
        use_transformer=False,
        reward_mode="full",
        seed=seed,
        resource_curriculum=None,
    )


def train_vanilla_ppo(
    *,
    total_timesteps: int = CANONICAL_TIMESTEPS,
    seed: int = 42,
    save_dir: Optional[Path] = None,
) -> BaselineTrainingRecord:
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback

    save_dir = save_dir or ROOT / "models" / "fair_baselines" / "ppo"
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = save_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    env = _make_training_env(seed)
    obs_dim = int(env.observation_space.shape[0])

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=FAIR_HYPERPARAMS["learning_rate"],
        gamma=FAIR_HYPERPARAMS["gamma"],
        n_steps=FAIR_HYPERPARAMS["n_steps"],
        batch_size=FAIR_HYPERPARAMS["batch_size"],
        policy_kwargs={"net_arch": dict(pi=[256, 128], vf=[256, 128])},
        seed=seed,
        verbose=0,
    )

    t0 = time.time()
    model.learn(
        total_timesteps=total_timesteps,
        callback=CheckpointCallback(
            save_freq=max(25_000, total_timesteps // 10),
            save_path=str(ckpt_dir),
            name_prefix="ppo",
        ),
        reset_num_timesteps=True,
    )
    runtime = time.time() - t0

    final_path = save_dir / f"ppo_{total_timesteps}_seed{seed}.zip"
    model.save(str(final_path))

    record = BaselineTrainingRecord(
        policy_id="fair_ppo",
        algorithm="PPO",
        seed=seed,
        total_timesteps=total_timesteps,
        checkpoint=str(final_path.relative_to(ROOT)),
        config={**FAIR_HYPERPARAMS, "use_transformer": False, "reward_mode": "full"},
        runtime_seconds=runtime,
        timestamp=datetime.now().isoformat(),
        observation_dim=obs_dim,
        action_space="Discrete(6)",
        use_safety_in_training=False,
        resource_curriculum=None,
        notes="Vanilla SB3 PPO on SafeTraumaEnv; safety applied at eval only via BenchmarkSuite.",
    )
    _append_manifest(record)
    return record


def train_fair_dqn(
    *,
    total_timesteps: int = CANONICAL_TIMESTEPS,
    seed: int = 42,
    save_dir: Optional[Path] = None,
) -> BaselineTrainingRecord:
    from stable_baselines3 import DQN
    from stable_baselines3.common.callbacks import CheckpointCallback

    save_dir = save_dir or ROOT / "models" / "fair_baselines" / "dqn"
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = save_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    env = _make_training_env(seed)
    obs_dim = int(env.observation_space.shape[0])

    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=FAIR_HYPERPARAMS["learning_rate"],
        gamma=FAIR_HYPERPARAMS["gamma"],
        batch_size=FAIR_HYPERPARAMS["batch_size"],
        buffer_size=100_000,
        learning_starts=1000,
        seed=seed,
        verbose=0,
    )

    t0 = time.time()
    model.learn(
        total_timesteps=total_timesteps,
        callback=CheckpointCallback(
            save_freq=max(25_000, total_timesteps // 10),
            save_path=str(ckpt_dir),
            name_prefix="dqn",
        ),
        reset_num_timesteps=True,
    )
    runtime = time.time() - t0

    final_path = save_dir / f"dqn_{total_timesteps}_seed{seed}.zip"
    model.save(str(final_path))

    record = BaselineTrainingRecord(
        policy_id="fair_dqn",
        algorithm="DQN",
        seed=seed,
        total_timesteps=total_timesteps,
        checkpoint=str(final_path.relative_to(ROOT)),
        config={**FAIR_HYPERPARAMS, "buffer_size": 100_000, "use_transformer": False},
        runtime_seconds=runtime,
        timestamp=datetime.now().isoformat(),
        observation_dim=obs_dim,
        action_space="Discrete(6)",
        use_safety_in_training=False,
        resource_curriculum=None,
        notes="SB3 DQN on SafeTraumaEnv; compatible with Discrete(6) action space.",
    )
    _append_manifest(record)
    return record


def register_pretrained_baseline(
    policy_id: str,
    algorithm: str,
    checkpoint: str,
    *,
    total_timesteps: int,
    seed: int = 42,
    use_safety_in_training: bool = True,
    resource_curriculum: Optional[str] = None,
    notes: str = "",
) -> BaselineTrainingRecord:
    """Register Safe PPO / RC-Safe-PPO checkpoints trained via existing pipelines."""
    path = ROOT / checkpoint
    obs_dim = 12
    try:
        from stable_baselines3.common.save_util import load_from_zip_file
        data, _, _ = load_from_zip_file(str(path), print_system_info=False)
        obs_dim = int(data["observation_space"].shape[0])
    except Exception:
        pass

    record = BaselineTrainingRecord(
        policy_id=policy_id,
        algorithm=algorithm,
        seed=seed,
        total_timesteps=total_timesteps,
        checkpoint=checkpoint,
        config=FAIR_HYPERPARAMS,
        runtime_seconds=0.0,
        timestamp=datetime.now().isoformat(),
        observation_dim=obs_dim,
        action_space="Discrete(6)",
        use_safety_in_training=use_safety_in_training,
        resource_curriculum=resource_curriculum,
        notes=notes,
    )
    _append_manifest(record)
    return record


def load_fair_baseline_policy(policy_id: str, checkpoint: Optional[str] = None):
    """Load a trained fair baseline for evaluation."""
    from stable_baselines3 import DQN, PPO

    manifest = load_manifest()
    entry = next((m for m in manifest if m["policy_id"] == policy_id), None)
    ckpt = checkpoint or (entry["checkpoint"] if entry else None)
    if not ckpt:
        raise FileNotFoundError(f"No checkpoint for policy_id={policy_id}")

    path = ROOT / ckpt
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint missing: {path}")

    algo = (entry or {}).get("algorithm", "PPO")
    env = _make_training_env(42)
    if algo == "DQN":
        return DQN.load(str(path), env=env)
    return PPO.load(str(path), env=env)


MANIFEST_PATH = ROOT / "results" / "fair_baselines_manifest.json"


def _append_manifest(record: BaselineTrainingRecord) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing: List[Dict] = []
    if MANIFEST_PATH.exists():
        existing = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    existing = [e for e in existing if not (e["policy_id"] == record.policy_id and e["seed"] == record.seed)]
    existing.append(asdict(record))
    MANIFEST_PATH.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def load_manifest() -> List[Dict[str, Any]]:
    if not MANIFEST_PATH.exists():
        return []
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def ensure_pretrained_registrations() -> None:
    """Register canonical Safe PPO and RC-Safe-PPO if checkpoints exist."""
    registrations = [
        (
            "safe_ppo",
            "Adaptive Safe PPO",
            "models/mortality_focus/checkpoints/adaptive_safe_ppo_250000_steps.zip",
            250_000,
            "full_resource",
            "Model A — full-resource Safe PPO (Belief Transformer seq_len=4).",
        ),
        (
            "rc_safe_ppo",
            "RC-Safe-PPO",
            "models/resource_aware_mixed/adaptive_safe_ppo.zip",
            250_000,
            "mixed_resource",
            "Model B — mixed resource curriculum (primary result).",
        ),
    ]
    for pid, algo, ckpt, steps, curr, notes in registrations:
        if (ROOT / ckpt).exists():
            register_pretrained_baseline(
                pid, algo, ckpt,
                total_timesteps=steps,
                resource_curriculum=curr,
                notes=notes,
            )
