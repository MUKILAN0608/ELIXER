"""Training script: Adaptive Safe PPO + benchmark + W&B tracking."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.experiment import ELIXIRConfig
from experiments.benchmark import BenchmarkSuite, create_baseline_policies
from publication.reporter import PublicationReporter
from reproducibility.seed import set_global_seed
from reproducibility.tracker import ExperimentConfig, ExperimentTracker


def _find_latest_checkpoint(checkpoint_dir: Path) -> str | None:
    if not checkpoint_dir.exists():
        return None
    ckpts = list(checkpoint_dir.glob("adaptive_safe_ppo_*_steps.zip"))
    if not ckpts:
        return None

    def _step_num(path: Path) -> int:
        try:
            return int(path.stem.split("_")[-2])
        except (ValueError, IndexError):
            return 0

    ckpts.sort(key=_step_num)
    return str(ckpts[-1])


def _obs_dim_from_checkpoint(path: str) -> int | None:
    try:
        from stable_baselines3.common.save_util import load_from_zip_file
        data, _, _ = load_from_zip_file(str(path), print_system_info=False)
        return int(data["observation_space"].shape[0])
    except Exception:
        return None


def _apply_checkpoint_obs_config(config: ELIXIRConfig, checkpoint_path: str) -> ELIXIRConfig:
    obs_dim = _obs_dim_from_checkpoint(checkpoint_path)
    if obs_dim is None or not config.use_transformer:
        return config
    if obs_dim > 12 and obs_dim % 12 == 0:
        config.hyperparameters = dict(config.hyperparameters)
        config.hyperparameters["transformer_seq_len"] = obs_dim // 12
        print(f"[ELIXIR] Inferred transformer_seq_len={obs_dim // 12} from checkpoint")
    return config


def _build_agent(config: ELIXIRConfig, resume_path: str | None = None):
    hp = config.hyperparameters

    if config.algorithm in ("resource_constrained_safe_ppo", "rc_safe_ppo", "main_track_rc_safe_ppo"):
        from rl.algorithms.resource_constrained_safe_ppo import (
            ResourceConstrainedSafePPO,
            build_main_track_rc_safe_ppo,
        )

        if config.training_coupled_curriculum or config.algorithm == "main_track_rc_safe_ppo":
            agent = build_main_track_rc_safe_ppo(
                learning_rate=hp.get("learning_rate", 3e-4),
                gamma=hp.get("gamma", 0.99),
                n_steps=hp.get("n_steps", 2048),
                batch_size=hp.get("batch_size", 64),
                risk_penalty_weight=hp.get("risk_penalty_weight", 1.0),
                death_penalty=hp.get("death_penalty", -100.0),
                survival_bonus=hp.get("survival_bonus", 50.0),
                transformer_seq_len=hp.get("transformer_seq_len", 4),
                transformer_features_dim=hp.get("transformer_features_dim", 128),
                transformer_layers=hp.get("transformer_layers", 2),
                transformer_nhead=hp.get("transformer_nhead", 4),
                coupled_curriculum=config.training_coupled_curriculum or "main_track",
                resource_reward_shaping=config.resource_reward_shaping,
                resource_reward_weight=config.resource_reward_weight,
                reward_mode=config.reward_mode,
                training_seed=config.seed,
            )
        else:
            agent = ResourceConstrainedSafePPO(
                use_transformer=config.use_transformer,
                learning_rate=hp.get("learning_rate", 3e-4),
                gamma=hp.get("gamma", 0.99),
                n_steps=hp.get("n_steps", 2048),
                batch_size=hp.get("batch_size", 64),
                risk_penalty_weight=hp.get("risk_penalty_weight", 1.0),
                death_penalty=hp.get("death_penalty", -100.0),
                survival_bonus=hp.get("survival_bonus", 50.0),
                transformer_seq_len=hp.get("transformer_seq_len", 4),
                transformer_features_dim=hp.get("transformer_features_dim", 128),
                transformer_layers=hp.get("transformer_layers", 2),
                transformer_nhead=hp.get("transformer_nhead", 4),
                resource_curriculum=config.training_resource_curriculum if config.use_curriculum else None,
                resource_regimes=config.training_resource_regimes or None,
                coupled_curriculum=None,
                resource_reward_shaping=config.resource_reward_shaping,
                resource_reward_weight=config.resource_reward_weight,
                reward_mode=config.reward_mode,
                training_seed=config.seed,
            ).build()
    else:
        from rl.algorithms.adaptive_safe_ppo import AdaptiveSafePPO

        agent = AdaptiveSafePPO(
            use_transformer=config.use_transformer,
            use_quantum=config.use_quantum,
            use_neuro_symbolic=config.use_neuro_symbolic,
            learning_rate=hp.get("learning_rate", 3e-4),
            gamma=hp.get("gamma", 0.99),
            n_steps=hp.get("n_steps", 2048),
            batch_size=hp.get("batch_size", 64),
            risk_penalty_weight=hp.get("risk_penalty_weight", 1.0),
            death_penalty=hp.get("death_penalty", -100.0),
            survival_bonus=hp.get("survival_bonus", 50.0),
            transformer_seq_len=hp.get("transformer_seq_len", 8),
            transformer_features_dim=hp.get("transformer_features_dim", 128),
            transformer_layers=hp.get("transformer_layers", 2),
            transformer_nhead=hp.get("transformer_nhead", 4),
            quantum_n_qubits=hp.get("quantum_n_qubits", 4),
            quantum_layers=hp.get("quantum_layers", 3),
            symbolic_dim=hp.get("symbolic_dim", 32),
            resource_curriculum=config.training_resource_curriculum if config.use_curriculum else None,
            resource_regimes=config.training_resource_regimes or None,
            reward_mode=config.reward_mode,
            training_seed=config.seed,
        ).build()

    if resume_path and Path(resume_path).exists():
        print(f"[ELIXIR] Resuming from checkpoint: {resume_path}")
        agent.load(resume_path)

    return agent


def train_and_benchmark(
    config_path: str = "config/default_experiment.yaml",
    resume: bool = False,
    benchmark_only: bool = False,
) -> dict:
    path = Path(config_path)
    config = ELIXIRConfig.from_yaml(str(path)) if path.suffix == ".yaml" else ELIXIRConfig.from_json(str(path))

    model_dir = Path(config.logging.get("model_dir", "models/"))
    checkpoint_dir = Path(config.logging.get("checkpoint_dir", model_dir / "checkpoints"))
    save_path = model_dir / "adaptive_safe_ppo"
    latest_ckpt = checkpoint_dir / "adaptive_safe_ppo_latest.zip"

    set_global_seed(config.seed)

    use_wandb = config.logging.get("use_wandb", False)
    tracker = ExperimentTracker(
        ExperimentConfig(
            name=config.logging.get("run_name", "adaptive_safe_ppo_full"),
            algorithm=config.algorithm,
            seed=config.seed,
            total_timesteps=config.total_timesteps,
            hyperparameters=config.hyperparameters,
            tags=["training", "benchmark"],
        ),
        log_dir=config.logging.get("log_dir", "logs/") + "experiments",
        use_tensorboard=config.logging.get("use_tensorboard", True),
        use_wandb=use_wandb,
    )

    trained = None

    if not benchmark_only:
        print(f"[ELIXIR] Training {config.algorithm} for {config.total_timesteps} timesteps...")
        print(f"[ELIXIR] Transformer: {config.use_transformer}, Quantum: {config.use_quantum}, "
              f"Neuro-Symbolic: {config.use_neuro_symbolic}, W&B: {use_wandb}")

        resume_path = _find_latest_checkpoint(checkpoint_dir) if resume else None
        if resume and not resume_path and save_path.with_suffix(".zip").exists():
            resume_path = str(save_path)

        agent = _build_agent(config, resume_path=resume_path)

        try:
            from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
        except ImportError:
            BaseCallback = object
            CheckpointCallback = None

        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)

        callbacks = []

        class TrackingCallback(BaseCallback):
            def __init__(self, tracker_ref, freq=2048):
                super().__init__()
                self.tracker_ref = tracker_ref
                self.freq = freq

            def _on_step(self):
                if self.num_timesteps % self.freq == 0:
                    self.tracker_ref.log_scalar("train/timesteps", self.num_timesteps)
                    ep_rew = self.logger.name_to_value.get("rollout/ep_rew_mean")
                    if ep_rew is not None:
                        self.tracker_ref.log_scalar("train/ep_rew_mean", ep_rew)
                return True

        callbacks.append(TrackingCallback(tracker))

        if CheckpointCallback is not None:
            ckpt_freq = config.logging.get("checkpoint_freq", 25000)
            callbacks.append(
                CheckpointCallback(
                    save_freq=ckpt_freq,
                    save_path=str(checkpoint_dir),
                    name_prefix="adaptive_safe_ppo",
                )
            )

        reset_timesteps = resume_path is None
        agent.learn(
            total_timesteps=config.total_timesteps,
            callback=callbacks,
            reset_num_timesteps=reset_timesteps,
        )

        agent.save(str(save_path))
        trained = agent
        tracker.save_checkpoint_meta(str(save_path), {"timesteps": config.total_timesteps})

        # Copy to dashboard checkpoint location
        live_dir = model_dir / "live_checkpoints"
        live_dir.mkdir(parents=True, exist_ok=True)
        src = Path(str(save_path) + ".zip")
        if src.exists():
            shutil.copy(src, live_dir / "model_latest.zip")
            print(f"[ELIXIR] Dashboard checkpoint: {live_dir / 'model_latest.zip'}")
    else:
        print("[ELIXIR] Benchmark-only mode — loading saved model...")
        ckpt = save_path.with_suffix(".zip")
        explicit = config.logging.get("benchmark_checkpoint")
        if explicit and Path(explicit).exists():
            load_path = str(Path(explicit).resolve())
        else:
            target = checkpoint_dir / f"adaptive_safe_ppo_{config.total_timesteps}_steps.zip"
            latest = _find_latest_checkpoint(checkpoint_dir)
            load_path = str(target) if target.exists() else (latest if latest else str(ckpt))
        if not Path(load_path).exists():
            raise FileNotFoundError(f"No trained model at {load_path}. Run training first.")
        print(f"[ELIXIR] Loading checkpoint: {load_path}")
        config = _apply_checkpoint_obs_config(config, load_path)
        agent = _build_agent(config)
        agent.load(load_path)
        trained = agent

    print("[ELIXIR] Running benchmark suite...")
    from env.trauma_env import TraumaEnv

    baseline_policies = create_baseline_policies(model=None)
    standard_suite = BenchmarkSuite(
        env_factory=lambda: TraumaEnv(seed=config.seed),
        n_episodes=config.benchmark_episodes,
        seed=config.seed,
    )
    results = standard_suite.run(baseline_policies)

    # Evaluate trained model on its own environment (may use transformer obs)
    if trained is not None:
        def trained_env_factory():
            if hasattr(trained, "env") and trained.env is not None:
                return trained.env
            return TraumaEnv(seed=config.seed)

        trained_suite = BenchmarkSuite(
            env_factory=trained_env_factory,
            n_episodes=config.benchmark_episodes,
            seed=config.seed,
        )
        policy_key = "adaptive_safe_ppo" if config.algorithm == "adaptive_safe_ppo" else "trained"
        results[policy_key] = trained_suite._evaluate_policy(trained, policy_key)

    bench_dict = {name: r.metrics for name, r in results.items()}
    comparison = standard_suite.compare(results, baseline="random")

    for policy_name, metrics in bench_dict.items():
        for metric, value in metrics.items():
            tracker.log_scalar(f"benchmark/{policy_name}/{metric}", value)

    reporter = PublicationReporter(output_dir="publications")
    reporter.save_benchmark_table(bench_dict)
    reporter.save_latex_table(bench_dict)
    reporter.plot_benchmark_comparison(bench_dict, metric="total_reward")
    reporter.plot_benchmark_comparison(bench_dict, metric="mortality_rate")
    report_path = reporter.generate_report(bench_dict, config=config.to_dict())

    output = {
        "benchmark": bench_dict,
        "comparison": comparison,
        "report": report_path,
        "model_path": str(save_path),
    }

    if config.use_neuro_symbolic and config.use_quantum:
        out_path = Path("logs/full_hybrid_training_results.json")
    elif config.use_quantum:
        out_path = Path("logs/quantum_training_results.json")
    else:
        out_path = Path("logs/training_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, default=str)
    if config.use_quantum or config.use_neuro_symbolic:
        print(f"[ELIXIR] Hybrid results: {out_path}")

    tracker.close()
    print(f"[ELIXIR] Complete. Report: {report_path}")
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/train_production.yaml")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--benchmark-only", action="store_true")
    args = parser.parse_args()
    train_and_benchmark(args.config, resume=args.resume, benchmark_only=args.benchmark_only)


if __name__ == "__main__":
    main()
