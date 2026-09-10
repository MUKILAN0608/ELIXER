"""Counterfactual action analysis via simulator rollouts."""

from __future__ import annotations

from typing import Any, Dict, List

from config.experiment import ELIXIRConfig
from env.trauma_env import TraumaEnv
from experiments.study_utils import experiment_output_dir, save_study_artifacts
from rl.research.counterfactual import CounterfactualEvaluator
from rl.reward import compute_reward


def run_counterfactual_study(config: ELIXIRConfig, n_decisions: int = 15) -> Dict[str, Any]:
    env = TraumaEnv(seed=config.seed)
    evaluator = CounterfactualEvaluator(env, rollout_steps=8)
    records: List[Dict[str, Any]] = []

    obs, _ = env.reset(seed=config.seed)
    for step in range(min(config.max_steps, 80)):
        if len(records) >= n_decisions:
            break
        state = obs[-12:] if len(obs) > 12 else obs
        mortality = float(state[11])
        if mortality > 0.35:
            chosen = 3 if mortality > 0.55 else 1
            alts = evaluator.evaluate_alternatives(state, chosen, compute_reward)
            best = max(alts, key=lambda a: alts[a]["cumulative_reward"])
            records.append({
                "step": step,
                "mortality_risk": mortality,
                "chosen_action": chosen,
                "best_action": int(best),
                "regret": float(alts[best]["cumulative_reward"] - alts[chosen]["cumulative_reward"]),
            })
        obs, _, term, trunc, _ = env.step(1)
        if term or trunc:
            break

    summary = {"n_decisions": len(records), "records": records}
    output_dir = experiment_output_dir(config, "counterfactual")
    save_study_artifacts(output_dir, config, {"summary": summary})
    return {"output_dir": str(output_dir), "summary": summary}
