"""ELIXIR main entry point with research platform support."""

from __future__ import annotations

import argparse

import numpy as np

from config.settings import RANDOM_SEED, TRAINING
from env.trauma_env import TraumaEnv
from reproducibility.seed import set_global_seed
from rl.agent import create_agent
from rl.algorithms.adaptive_safe_ppo import AdaptiveSafePPO
from rl.expert.expert_policy import ExpertPolicy
from rl.offline.hybrid_trainer import HybridTrainer, LearningMode
from safety.risk_controller import RiskController
from utils.metrics import MetricsTracker
from utils.logger import Logger


def train_model(algorithm: str = "ppo", timesteps: int | None = None):
    timesteps = timesteps or TRAINING["total_timesteps"]

    if algorithm == "adaptive_safe_ppo":
        agent = AdaptiveSafePPO().build()
        agent.learn(total_timesteps=timesteps)
        agent.save("models/adaptive_safe_ppo")
        return agent

    model, env = create_agent()
    model.learn(total_timesteps=timesteps)
    model.save("models/elixir_model")
    return model


def evaluate_model(model, episodes: int = 5, use_explanations: bool = False):
    from explainability.explainer import ELIXIRExplainer

    env = TraumaEnv(use_safety=True)
    risk = RiskController()
    metrics = MetricsTracker()
    logger = Logger()
    explainer = ELIXIRExplainer() if use_explanations else None

    for episode in range(episodes):
        state, info = env.reset()
        risk.reset()
        metrics.reset()
        done = False
        step = 0

        while not done and step < 200:
            action, _ = model.predict(state)
            safe_action, safety_info = risk.enforce_safety_with_info(action, state)

            next_state, reward, terminated, truncated, step_info = env.step(safe_action)
            risk_penalty, catastrophic = risk.evaluate_risk(next_state)
            reward += risk_penalty

            metrics.update(next_state, reward, action=safe_action, info=step_info)
            logger.log_step(step, next_state, reward, action=safe_action)

            if explainer:
                explanation = explainer.explain(
                    state, safe_action, safety_info=safety_info,
                )
                if step == 0:
                    logger.log_message(f"Explanation: {explanation.reasoning[0]}")

            state = next_state
            step += 1
            done = terminated or truncated

            if catastrophic:
                logger.log_message("Catastrophic instability detected.")
                break

        summary = metrics.compute_summary()
        logger.log_episode(episode + 1, summary)
        logger.log_message(f"Episode {episode + 1} Summary: {summary}")


def main():
    parser = argparse.ArgumentParser(description="ELIXIR Research Platform")
    parser.add_argument("--algorithm", default="ppo", choices=["ppo", "adaptive_safe_ppo"])
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--mode", default="train", choices=["train", "eval", "demo"])
    parser.add_argument("--explain", action="store_true")
    args = parser.parse_args()

    set_global_seed(args.seed)
    print("Starting ELIXIR...")

    if args.mode == "demo":
        env = TraumaEnv()
        expert = ExpertPolicy()
        state, _ = env.reset()
        for step in range(10):
            action, _ = expert.predict(state)
            state, reward, term, trunc, info = env.step(action)
            print(f"Step {step}: action={action}, reward={reward:.2f}, BP={state[0]:.0f}")
            if term or trunc:
                break
        return

    print(f"Training with {args.algorithm}...")
    model = train_model(args.algorithm, args.timesteps)

    print("Evaluating ELIXIR...")
    evaluate_model(model, episodes=args.episodes, use_explanations=args.explain)

    print("ELIXIR Execution Complete.")


if __name__ == "__main__":
    main()
