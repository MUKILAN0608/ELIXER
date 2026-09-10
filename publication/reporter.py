"""Publication reporter — tables, LaTeX, figures, and markdown reports."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


class PublicationReporter:
    """Generate benchmark tables, LaTeX, plots, and summary reports."""

    def __init__(self, output_dir: str = "publication"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_benchmark_table(self, data: Dict[str, Dict[str, Any]], filename: str = "benchmark_table.csv") -> str:
        if not data:
            return ""
        metrics = sorted({k for v in data.values() if isinstance(v, dict) for k in v})
        path = self.output_dir / filename
        with open(path, "w", encoding="utf-8") as f:
            f.write("policy," + ",".join(metrics) + "\n")
            for policy, vals in data.items():
                if not isinstance(vals, dict):
                    continue
                row = [policy] + [str(vals.get(m, "")) for m in metrics]
                f.write(",".join(row) + "\n")
        return str(path)

    def save_latex_table(
        self,
        data: Dict[str, Dict[str, Any]],
        *,
        label: str = "tab:benchmark",
        caption: str = "Benchmark comparison",
        metrics: Optional[list] = None,
        filename: str = "benchmark_table.tex",
    ) -> str:
        if not data:
            return ""
        if metrics is None:
            metrics = ["mortality_rate", "survival_time", "organ_damage", "constraint_violations"]
            metrics = [m for m in metrics if any(m in v for v in data.values() if isinstance(v, dict))]
        path = self.output_dir / filename
        lines = [
            "\\begin{table}[h]",
            "\\centering",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            "\\begin{tabular}{l" + "r" * len(metrics) + "}",
            "\\toprule",
            "Policy & " + " & ".join(m.replace("_", "\\_") for m in metrics) + " \\\\",
            "\\midrule",
        ]
        for policy, vals in data.items():
            if not isinstance(vals, dict):
                continue
            cells = []
            for m in metrics:
                v = vals.get(m, "")
                if isinstance(v, float) and 0 <= v <= 1 and "rate" in m:
                    cells.append(f"{v:.1%}")
                elif isinstance(v, float):
                    cells.append(f"{v:.2f}")
                else:
                    cells.append(str(v))
            lines.append(policy.replace("_", "\\_") + " & " + " & ".join(cells) + " \\\\")
        lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
        path.write_text("\n".join(lines), encoding="utf-8")
        return str(path)

    def plot_benchmark_comparison(
        self,
        data: Dict[str, Dict[str, Any]],
        metric: str = "mortality_rate",
        filename: Optional[str] = None,
    ) -> Optional[str]:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return None

        labels, values = [], []
        for key, vals in data.items():
            if isinstance(vals, dict) and metric in vals:
                labels.append(str(key))
                values.append(float(vals[metric]))

        if not labels:
            return None

        fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.8), 4))
        ax.bar(range(len(labels)), values, color="#2563eb")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylabel(metric.replace("_", " "))
        ax.set_title(f"Benchmark: {metric.replace('_', ' ')}")
        fig.tight_layout()
        out_name = filename or f"benchmark_{metric}.png"
        path = self.output_dir / out_name
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return str(path)

    def generate_report(
        self,
        data: Dict[str, Dict[str, Any]],
        *,
        config: Optional[Dict[str, Any]] = None,
        title: str = "ELIXIR Benchmark Report",
    ) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.output_dir / f"report_{ts}.json"
        payload = {
            "title": title,
            "timestamp": datetime.now().isoformat(),
            "config": config or {},
            "results": data,
        }
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        md_path = self.output_dir / f"report_{ts}.md"
        lines = [f"# {title}", "", f"Generated: {payload['timestamp']}", ""]
        if data:
            lines.append("| Policy | Mortality | Survival time |")
            lines.append("|:-------|----------:|--------------:|")
            for policy, vals in data.items():
                if not isinstance(vals, dict):
                    continue
                m = vals.get("mortality_rate", float("nan"))
                s = vals.get("survival_time", float("nan"))
                m_str = f"{m:.1%}" if isinstance(m, (int, float)) else str(m)
                s_str = f"{s:.1f}" if isinstance(s, (int, float)) else str(s)
                lines.append(f"| {policy} | {m_str} | {s_str} |")
        md_path.write_text("\n".join(lines), encoding="utf-8")
        return str(path)
