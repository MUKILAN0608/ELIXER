"""Automated ablation study framework."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from config.experiment import ELIXIRConfig
from experiments.benchmark import BenchmarkSuite


ABLATION_COMPONENTS = [
    "safety_controller",
    "risk_reward",
    "bayesian_module",
    "transformer",
    "patient_variability",
    "world_model",
    "counterfactual",
    "curriculum",
]


@dataclass
class AblationStudy:
    """Run systematic ablation experiments removing one component at a time."""

    base_config: ELIXIRConfig = field(default_factory=ELIXIRConfig)
    n_episodes: int = 30
    components: List[str] = field(default_factory=lambda: list(ABLATION_COMPONENTS))

    def _config_with_ablation(self, disabled: str) -> ELIXIRConfig:
        cfg = ELIXIRConfig(**self.base_config.to_dict())
        cfg.ablation = {k: k != disabled for k in self.components}
        cfg.ablation[disabled] = False
        return cfg

    def _make_env_factory(self, config: ELIXIRConfig):
        def factory():
            from env.trauma_env import TraumaEnv
            return TraumaEnv(
                max_steps=config.max_steps,
                use_safety=config.ablation.get("safety_controller", True),
                use_hierarchical_safety=config.use_hierarchical_safety,
                integrate_safety_reward=config.ablation.get("risk_reward", True),
            )
        return factory

    def _make_policy(self, config: ELIXIRConfig):
        if config.algorithm == "adaptive_safe_ppo":
            from rl.algorithms.adaptive_safe_ppo import AdaptiveSafePPO
            agent = AdaptiveSafePPO()
            agent.build()
            return agent

        from rl.agent import create_agent
        model, _ = create_agent()
        return model

    def run(self) -> Dict[str, Any]:
        results = {}

        # Full model baseline
        full_cfg = self.base_config
        suite = BenchmarkSuite(
            env_factory=self._make_env_factory(full_cfg),
            n_episodes=self.n_episodes,
        )
        full_policy = self._make_policy(full_cfg)
        full_result = suite._evaluate_policy(full_policy, "full_model")
        results["full_model"] = full_result.metrics

        # Ablate each component
        for component in self.components:
            cfg = self._config_with_ablation(component)
            ablated_suite = BenchmarkSuite(
                env_factory=self._make_env_factory(cfg),
                n_episodes=self.n_episodes,
            )
            policy = self._make_policy(cfg)
            ablation_result = ablated_suite._evaluate_policy(
                policy, f"no_{component}"
            )
            results[f"no_{component}"] = ablation_result.metrics

        # Compute deltas vs full model
        deltas = {}
        for key, metrics in results.items():
            if key == "full_model":
                continue
            deltas[key] = {
                m: metrics.get(m, 0) - results["full_model"].get(m, 0)
                for m in full_result.metrics
            }

        return {
            "results": results,
            "deltas": deltas,
            "components_ablated": self.components,
        }

    def save(self, output: Dict, output_dir: str = "logs/ablations") -> str:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = out / f"ablation_{ts}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2)
        return str(path)

    def to_latex_table(self, results: Dict[str, Dict]) -> str:
        """Generate publication-ready LaTeX table."""
        metrics = ["mortality_rate", "survival_time", "total_reward", "mean_bp"]
        lines = [
            r"\begin{table}[h]",
            r"\centering",
            r"\caption{Ablation Study Results}",
            r"\begin{tabular}{l" + "r" * len(metrics) + "}",
            r"\toprule",
            "Configuration & " + " & ".join(m.replace("_", " ").title() for m in metrics) + r" \\",
            r"\midrule",
        ]

        for name, m in results.items():
            row = name.replace("_", " ").title()
            for metric in metrics:
                val = m.get(metric, 0)
                row += f" & {val:.3f}"
            lines.append(row + r" \\")

        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
        return "\n".join(lines)
