"""Publication-ready report and figure generation."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


class PublicationReporter:
    """Generate experiment logs, tables, figures, and LaTeX for publications."""

    def __init__(self, output_dir: str = "publications"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    def save_benchmark_table(
        self,
        results: Dict[str, Dict[str, float]],
        filename: Optional[str] = None,
    ) -> str:
        filename = filename or f"benchmark_table_{self.run_id}.csv"
        path = self.output_dir / filename

        policies = list(results.keys())
        metrics = list(next(iter(results.values())).keys())

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Policy"] + metrics)
            for policy, m in results.items():
                writer.writerow([policy] + [f"{m.get(k, 0):.4f}" for k in metrics])

        return str(path)

    def save_latex_table(
        self,
        results: Dict[str, Dict[str, float]],
        caption: str = "Benchmark comparison across policies",
        label: str = "tab:benchmark",
    ) -> str:
        metrics = list(next(iter(results.values())).keys())
        lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            r"\begin{tabular}{l" + "r" * len(metrics) + "}",
            r"\toprule",
            "Policy & " + " & ".join(m.replace("_", r"\_") for m in metrics) + r" \\",
            r"\midrule",
        ]

        for policy, m in results.items():
            row = policy.replace("_", r"\_")
            for metric in metrics:
                row += f" & {m.get(metric, 0):.3f}"
            lines.append(row + r" \\")

        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
        latex = "\n".join(lines)

        path = self.output_dir / f"table_{self.run_id}.tex"
        path.write_text(latex, encoding="utf-8")
        return str(path)

    def plot_learning_curves(
        self,
        rewards: List[float],
        filename: Optional[str] = None,
    ) -> str:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        filename = filename or f"learning_curve_{self.run_id}.pdf"
        path = self.output_dir / filename

        fig, ax = plt.subplots(figsize=(8, 5))
        window = min(20, len(rewards))
        if window > 1:
            smoothed = np.convolve(rewards, np.ones(window) / window, mode="valid")
            ax.plot(smoothed, linewidth=2, label="Smoothed reward")
        ax.plot(rewards, alpha=0.3, label="Raw reward")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Cumulative Reward")
        ax.set_title("ELIXIR Training Learning Curve")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        return str(path)

    def plot_benchmark_comparison(
        self,
        results: Dict[str, Dict[str, float]],
        metric: str = "total_reward",
        filename: Optional[str] = None,
    ) -> str:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        filename = filename or f"benchmark_{metric}_{self.run_id}.pdf"
        path = self.output_dir / filename

        policies = list(results.keys())
        values = [results[p].get(metric, 0) for p in policies]

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(policies, values, color="steelblue", edgecolor="black")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(f"Benchmark Comparison: {metric.replace('_', ' ').title()}")
        ax.tick_params(axis="x", rotation=45)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{val:.2f}", ha="center", va="bottom", fontsize=9)
        fig.tight_layout()
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        return str(path)

    def generate_report(
        self,
        benchmark_results: Dict[str, Dict],
        ablation_results: Optional[Dict] = None,
        config: Optional[Dict] = None,
    ) -> str:
        report = {
            "title": "ELIXIR Experiment Report",
            "timestamp": datetime.now().isoformat(),
            "run_id": self.run_id,
            "config": config or {},
            "benchmark": benchmark_results,
            "ablation": ablation_results,
            "summary": self._generate_summary(benchmark_results),
            "figure_captions": {
                "learning_curve": "Training reward progression with moving average smoothing.",
                "benchmark": "Policy comparison across standard trauma-care metrics.",
            },
        }

        path = self.output_dir / f"report_{self.run_id}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        md_path = self.output_dir / f"report_{self.run_id}.md"
        md_path.write_text(self._to_markdown(report), encoding="utf-8")

        return str(path)

    def save_publication_table(
        self,
        results: Dict[str, Any],
        filename: Optional[str] = None,
    ) -> str:
        """Save primary metrics with 95% confidence intervals for publication."""
        filename = filename or f"publication_table_{self.run_id}.csv"
        path = self.output_dir / filename

        metrics = [
            "mortality_rate",
            "survival_time",
            "constraint_violations",
            "organ_damage",
            "safety_interventions",
        ]
        display_names = {
            "random": "Random",
            "rule_based": "Heuristic",
            "expert": "Expert (Rule-Based)",
            "adaptive_safe_ppo": "Adaptive Safe PPO (Ours)",
        }

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Policy",
                "Mortality (%)",
                "Mortality 95% CI",
                "Survival Time",
                "Survival 95% CI",
                "Constraint Violations",
                "Organ Damage",
                "Safety Interventions",
                "Episodes",
            ])
            for policy, result in results.items():
                m = result.metrics if hasattr(result, "metrics") else result
                ci = getattr(result, "confidence_intervals", {})
                name = display_names.get(policy, policy)
                mort = m.get("mortality_rate", 0) * 100
                mort_ci = ci.get("mortality_rate", {})
                surv = m.get("survival_time", 0)
                surv_ci = ci.get("survival_time", {})
                writer.writerow([
                    name,
                    f"{mort:.1f}",
                    f"[{mort_ci.get('low', mort / 100) * 100:.1f}, {mort_ci.get('high', mort / 100) * 100:.1f}]",
                    f"{surv:.1f}",
                    f"[{surv_ci.get('low', surv):.1f}, {surv_ci.get('high', surv):.1f}]",
                    f"{m.get('constraint_violations', 0):.1f}",
                    f"{m.get('organ_damage', 0):.3f}",
                    f"{m.get('safety_interventions', 0):.1f}",
                    getattr(result, "episodes", "—"),
                ])

        return str(path)

    def save_significance_table(
        self,
        comparison: Dict[str, Dict],
        baseline: str = "random",
        filename: Optional[str] = None,
    ) -> str:
        filename = filename or f"significance_table_{self.run_id}.csv"
        path = self.output_dir / filename

        display_names = {
            "random": "Random",
            "rule_based": "Heuristic",
            "expert": "Expert (Rule-Based)",
            "adaptive_safe_ppo": "Adaptive Safe PPO (Ours)",
        }

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Policy",
                "Metric",
                "Baseline Mean",
                "Policy Mean",
                "p-value",
                "Significant (p<0.05)",
                "Significant (p<0.01)",
            ])
            for policy, metrics in comparison.items():
                for metric, stats in metrics.items():
                    writer.writerow([
                        display_names.get(policy, policy),
                        metric,
                        f"{stats['baseline_mean']:.4f}",
                        f"{stats['policy_mean']:.4f}",
                        f"{stats['p_value']:.2e}",
                        "Yes" if stats.get("significant_005") else "No",
                        "Yes" if stats.get("significant_001") else "No",
                    ])

        return str(path)

    def save_publication_latex(
        self,
        results: Dict[str, Any],
        caption: str = "Benchmark comparison on trauma resuscitation simulator (mean $\\pm$ 95\\% CI).",
        label: str = "tab:elixir-benchmark",
    ) -> str:
        display_names = {
            "random": "Random",
            "rule_based": "Heuristic",
            "expert": "Expert",
            "adaptive_safe_ppo": "\\textbf{Adaptive Safe PPO (Ours)}",
        }
        order = ["random", "rule_based", "expert", "adaptive_safe_ppo"]

        lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{" + caption + "}",
            r"\label{" + label + "}",
            r"\begin{tabular}{lcccc}",
            r"\toprule",
            r"Policy & Mortality (\%) & Survival Time & Const. Viol. & Organ Damage \\",
            r"\midrule",
        ]

        for policy in order:
            if policy not in results:
                continue
            result = results[policy]
            m = result.metrics if hasattr(result, "metrics") else result
            ci = getattr(result, "confidence_intervals", {})
            mort = m.get("mortality_rate", 0) * 100
            mc = ci.get("mortality_rate", {})
            surv = m.get("survival_time", 0)
            sc = ci.get("survival_time", {})
            name = display_names.get(policy, policy)
            lines.append(
                f"{name} & "
                f"{mort:.1f} [{mc.get('low', 0)*100:.1f}, {mc.get('high', 0)*100:.1f}] & "
                f"{surv:.1f} [{sc.get('low', surv):.1f}, {sc.get('high', surv):.1f}] & "
                f"{m.get('constraint_violations', 0):.1f} & "
                f"{m.get('organ_damage', 0):.3f} \\\\"
            )

        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
        path = self.output_dir / f"publication_table_{self.run_id}.tex"
        path.write_text("\n".join(lines), encoding="utf-8")
        return str(path)

    def plot_publication_figure(
        self,
        results: Dict[str, Any],
        filename: Optional[str] = None,
    ) -> str:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        filename = filename or f"publication_figure_{self.run_id}.pdf"
        path = self.output_dir / filename

        order = ["random", "rule_based", "expert", "adaptive_safe_ppo"]
        labels = ["Random", "Heuristic", "Expert", "Adaptive Safe PPO\n(Ours)"]
        policies = [p for p in order if p in results]
        labels = labels[: len(policies)]

        mortality = []
        mort_err = []
        survival = []
        surv_err = []

        for p in policies:
            r = results[p]
            m = r.metrics if hasattr(r, "metrics") else r
            ci = getattr(r, "confidence_intervals", {})
            mort = m.get("mortality_rate", 0) * 100
            mc = ci.get("mortality_rate", {})
            mortality.append(mort)
            mort_err.append([
                mort - mc.get("low", mort / 100) * 100,
                mc.get("high", mort / 100) * 100 - mort,
            ])
            surv = m.get("survival_time", 0)
            sc = ci.get("survival_time", {})
            survival.append(surv)
            surv_err.append([surv - sc.get("low", surv), sc.get("high", surv) - surv])

        fig, axes = plt.subplots(1, 2, figsize=(11, 5))
        x = np.arange(len(policies))
        colors = ["#94a3b8", "#94a3b8", "#64748b", "#2563eb"]

        axes[0].bar(x, mortality, yerr=np.array(mort_err).T, capsize=4,
                    color=colors, edgecolor="black", linewidth=0.8)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(labels, fontsize=9)
        axes[0].set_ylabel("Mortality Rate (%)")
        axes[0].set_title("Mortality (lower is better)")
        axes[0].grid(axis="y", alpha=0.3)

        axes[1].bar(x, survival, yerr=np.array(surv_err).T, capsize=4,
                    color=colors, edgecolor="black", linewidth=0.8)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labels, fontsize=9)
        axes[1].set_ylabel("Survival Time (steps)")
        axes[1].set_title("Survival Time (higher is better)")
        axes[1].grid(axis="y", alpha=0.3)

        fig.suptitle("ELIXIR Policy Benchmark (n=100 episodes, 95% CI)", fontsize=12)
        fig.tight_layout()
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return str(path)

    def generate_publication_report(
        self,
        results: Dict[str, Any],
        comparison: Dict[str, Dict],
        config: Optional[Dict] = None,
        checkpoint: Optional[str] = None,
    ) -> str:
        bench_dict = {
            k: (v.metrics if hasattr(v, "metrics") else v)
            for k, v in results.items()
        }
        report = {
            "title": "ELIXIR Publication Benchmark Report",
            "timestamp": datetime.now().isoformat(),
            "run_id": self.run_id,
            "config": config or {},
            "checkpoint": checkpoint,
            "n_episodes": next(iter(results.values())).episodes if results else 0,
            "benchmark": bench_dict,
            "confidence_intervals": {
                k: getattr(v, "confidence_intervals", {})
                for k, v in results.items()
            },
            "statistical_comparison_vs_random": comparison,
            "summary": self._generate_publication_summary(results, comparison),
            "methods_note": (
                "Evaluation on coupled digital-twin trauma simulator with hierarchical "
                "5-level safety controller. Adaptive Safe PPO trained for 200k timesteps "
                "with Belief Transformer encoding. Baselines: random, heuristic, and "
                "rule-based expert clinician policy. Mortality CI: Wilson score interval; "
                "continuous metrics: bootstrap 95% CI (2000 resamples). "
                "Mortality significance: Fisher exact test; continuous metrics: Welch t-test."
            ),
        }

        path = self.output_dir / f"publication_report_{self.run_id}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        md_path = self.output_dir / f"publication_report_{self.run_id}.md"
        md_path.write_text(self._to_publication_markdown(report), encoding="utf-8")

        canonical = self.output_dir / "PUBLICATION_RESULTS.md"
        canonical.write_text(self._to_publication_markdown(report), encoding="utf-8")

        return str(path)

    def _generate_publication_summary(
        self,
        results: Dict[str, Any],
        comparison: Dict[str, Dict],
    ) -> str:
        if "adaptive_safe_ppo" not in results:
            return "Adaptive Safe PPO results not available."

        ours = results["adaptive_safe_ppo"]
        m = ours.metrics if hasattr(ours, "metrics") else ours
        lines = [
            f"Adaptive Safe PPO: {m.get('mortality_rate', 0):.1%} mortality, "
            f"{m.get('survival_time', 0):.1f} mean survival steps, "
            f"{m.get('constraint_violations', 0):.1f} constraint violations "
            f"({getattr(ours, 'episodes', '?')} episodes).",
        ]

        if "adaptive_safe_ppo" in comparison:
            comp = comparison["adaptive_safe_ppo"]
            if comp.get("mortality_rate", {}).get("significant_005"):
                p = comp["mortality_rate"]["p_value"]
                lines.append(f"Mortality significantly lower than random (p={p:.2e}).")
            if comp.get("survival_time", {}).get("significant_005"):
                p = comp["survival_time"]["p_value"]
                lines.append(f"Survival time significantly higher than random (p={p:.2e}).")

        return " ".join(lines)

    def _to_publication_markdown(self, report: Dict) -> str:
        lines = [
            f"# {report['title']}",
            "",
            f"**Generated:** {report['timestamp']}  ",
            f"**Episodes per policy:** {report.get('n_episodes', '—')}  ",
            f"**Checkpoint:** `{report.get('checkpoint', '—')}`",
            "",
            "## Summary",
            report["summary"],
            "",
            "## Primary Results",
            "",
            "| Policy | Mortality | Survival Time | Constraint Violations | Organ Damage |",
            "|--------|-----------|---------------|----------------------|--------------|",
        ]

        display = {
            "random": "Random",
            "rule_based": "Heuristic",
            "expert": "Expert",
            "adaptive_safe_ppo": "**Adaptive Safe PPO (Ours)**",
        }
        order = ["random", "rule_based", "expert", "adaptive_safe_ppo"]
        ci_all = report.get("confidence_intervals", {})
        bench = report.get("benchmark", {})

        for policy in order:
            if policy not in bench:
                continue
            m = bench[policy]
            ci = ci_all.get(policy, {})
            mc = ci.get("mortality_rate", {})
            sc = ci.get("survival_time", {})
            lines.append(
                f"| {display.get(policy, policy)} | "
                f"{m.get('mortality_rate', 0)*100:.1f}% "
                f"[{mc.get('low', 0)*100:.1f}, {mc.get('high', 0)*100:.1f}] | "
                f"{m.get('survival_time', 0):.1f} "
                f"[{sc.get('low', 0):.1f}, {sc.get('high', 0):.1f}] | "
                f"{m.get('constraint_violations', 0):.1f} | "
                f"{m.get('organ_damage', 0):.3f} |"
            )

        lines.extend([
            "",
            "## Statistical Significance vs Random",
            "",
        ])

        comp = report.get("statistical_comparison_vs_random", {})
        if "adaptive_safe_ppo" in comp:
            lines.append("| Metric | Random | Ours | p-value | Significant |")
            lines.append("|--------|--------|------|---------|-------------|")
            for metric, stats in comp["adaptive_safe_ppo"].items():
                sig = "**Yes**" if stats.get("significant_005") else "No"
                lines.append(
                    f"| {metric} | {stats['baseline_mean']:.3f} | "
                    f"{stats['policy_mean']:.3f} | {stats['p_value']:.2e} | {sig} |"
                )

        lines.extend([
            "",
            "## Methods",
            report.get("methods_note", ""),
            "",
            "## Limitations",
            "- Simulator-based evaluation only; not validated on real clinical data.",
            "- Expert and heuristic baselines are rule-based, not human clinicians.",
            "- Results specific to seed and scenario distribution used during training.",
        ])

        return "\n".join(lines)

    def _generate_summary(self, results: Dict[str, Dict]) -> str:
        if not results:
            return "No benchmark results available."
        best = min(results, key=lambda k: results[k].get("mortality_rate", 1.0))
        return (
            f"Best performing policy (lowest mortality): {best} "
            f"(mortality={results[best].get('mortality_rate', 0):.1%}, "
            f"survival_time={results[best].get('survival_time', 0):.1f})"
        )

    def _to_markdown(self, report: Dict) -> str:
        lines = [
            f"# {report['title']}",
            f"**Generated:** {report['timestamp']}",
            "",
            "## Summary",
            report["summary"],
            "",
            "## Benchmark Results",
        ]
        for policy, metrics in report.get("benchmark", {}).items():
            lines.append(f"### {policy}")
            for k, v in metrics.items():
                lines.append(f"- {k}: {v:.4f}")
            lines.append("")

        return "\n".join(lines)
