"""
Build canonical experiment registry and results database from raw outputs.

Every paper/README number must trace to rows in:
  - results/canonical_results.csv
  - results/experiment_registry.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
CANONICAL_CSV = RESULTS_DIR / "canonical_results.csv"
REGISTRY_JSON = RESULTS_DIR / "experiment_registry.json"
REGISTRY_CSV = RESULTS_DIR / "experiment_registry.csv"

CSV_COLUMNS = [
    "experiment_id",
    "model",
    "condition",
    "seed",
    "episodes",
    "mortality",
    "survival_time",
    "organ_damage",
    "safety_violations",
    "resource_usage",
    "checkpoint",
    "git_commit",
    "config_hash",
    "result_file",
    "timestamp",
]

MODEL_CHECKPOINTS = {
    "model_a": "models/mortality_focus/checkpoints/adaptive_safe_ppo_250000_steps.zip",
    "rc_safe_ppo": "models/resource_aware_mixed/adaptive_safe_ppo.zip",
    "main_track_rc": "models/main_track/adaptive_safe_ppo.zip",
    "rc_safe_ppo_plus": "models/main_track/adaptive_safe_ppo.zip",
}


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def file_hash(path: Path) -> str:
    if not path.exists():
        return "missing"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def config_hash(data: Any) -> str:
    raw = json.dumps(data, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _latest_run(prefix: str) -> Optional[Path]:
    matches = sorted(RESULTS_DIR.glob(f"{prefix}_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0] if matches else None


def _load_json(path: Path) -> Any:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _row(
    experiment_id: str,
    model: str,
    condition: str,
    seed: int,
    episodes: int,
    metrics: Dict[str, Any],
    checkpoint: str,
    result_file: str,
    config_data: Any,
    timestamp: str,
) -> Dict[str, Any]:
    return {
        "experiment_id": experiment_id,
        "model": model,
        "condition": condition,
        "seed": seed,
        "episodes": episodes,
        "mortality": metrics.get("mortality_rate"),
        "survival_time": metrics.get("survival_time"),
        "organ_damage": metrics.get("organ_damage"),
        "safety_violations": metrics.get("constraint_violations"),
        "resource_usage": metrics.get("blood_usage"),
        "checkpoint": checkpoint,
        "git_commit": git_commit(),
        "config_hash": config_hash(config_data),
        "result_file": result_file,
        "timestamp": timestamp,
    }


def extract_main_track_rows(run_dir: Path) -> Tuple[List[Dict], List[Dict]]:
    summary = _load_json(run_dir / "summary.json")
    config = _load_json(run_dir / "config.json") or {}
    metadata = _load_json(run_dir / "metadata.json") or {}
    ts = metadata.get("timestamp", datetime.fromtimestamp(run_dir.stat().st_mtime).isoformat())
    exp_id = run_dir.name

    canonical: List[Dict] = []
    registry: List[Dict] = []

    if not isinstance(summary, dict):
        return canonical, registry

    for condition, cdata in summary.items():
        if not isinstance(cdata, dict):
            continue
        by_seed = cdata.get("by_seed", {})
        aggregated = cdata.get("aggregated", {})
        episodes = int(config.get("benchmark_episodes", 50))

        for seed_str, seed_data in by_seed.items():
            if not isinstance(seed_data, dict):
                continue
            policy_map = {
                "rule_based": "heuristic",
                "belief_heuristic": "belief_heuristic",
                "model_a": "model_a",
                "rc_safe_ppo": "rc_safe_ppo",
                "main_track_rc": "rc_safe_ppo_plus",
            }
            for src, dst in policy_map.items():
                if src not in seed_data:
                    continue
                m = seed_data[src]
                if not isinstance(m, dict):
                    continue
                ck = MODEL_CHECKPOINTS.get(dst, "")
                canonical.append(_row(
                    exp_id, dst, condition, int(seed_str), episodes, m,
                    ck, str(run_dir / "summary.json"), config, ts,
                ))

        for model, agg in aggregated.items():
            if not isinstance(agg, dict):
                continue
            policy_map = {
                "rule_based": "heuristic",
                "model_a": "model_a",
                "rc_safe_ppo": "rc_safe_ppo",
                "main_track_rc": "rc_safe_ppo_plus",
            }
            dst = policy_map.get(model, model)
            ck = MODEL_CHECKPOINTS.get(dst, "")
            training = {
                "rc_safe_ppo": "config/train_resource_aware_mixed.yaml",
                "rc_safe_ppo_plus": "config/train_main_track.yaml",
                "model_a": "models/mortality_focus (250k steps)",
            }.get(dst, "N/A (baseline)")
            registry.append({
                "experiment_id": exp_id,
                "experiment_type": "neurips_main_track",
                "model": dst,
                "condition": condition,
                "training_config": training,
                "eval_config": "config/protocols/main_track.yaml",
                "checkpoint": ck,
                "checkpoint_hash": file_hash(ROOT / ck) if ck else "N/A",
                "seed": "multiseed",
                "episodes": episodes * agg.get("n_seeds", 5),
                "mortality": agg.get("mortality_mean"),
                "mortality_std": agg.get("mortality_std"),
                "result_file": str(run_dir / "summary.json"),
                "git_commit": git_commit(),
                "config_hash": config_hash(config),
                "timestamp": ts,
            })

    return canonical, registry


def extract_flat_study(run_dir: Path, experiment_type: str) -> Tuple[List[Dict], List[Dict]]:
    summary = _load_json(run_dir / "summary.json")
    config = _load_json(run_dir / "config.json") or {}
    metadata = _load_json(run_dir / "metadata.json") or {}
    ts = metadata.get("timestamp", datetime.fromtimestamp(run_dir.stat().st_mtime).isoformat())
    exp_id = run_dir.name
    canonical, registry = [], []

    if not isinstance(summary, dict):
        return canonical, registry

    if all(isinstance(v, dict) and "mortality_rate" in v for v in summary.values()):
        for policy, metrics in summary.items():
            canonical.append(_row(
                exp_id, policy, experiment_type, int(config.get("seed", 42)),
                int(config.get("benchmark_episodes", 50)), metrics, "",
                str(run_dir / "summary.json"), config, ts,
            ))
            registry.append({
                "experiment_id": exp_id,
                "experiment_type": experiment_type,
                "model": policy,
                "condition": experiment_type,
                "training_config": config.get("algorithm", "baseline"),
                "eval_config": str(run_dir / "config.json"),
                "checkpoint": config.get("checkpoint_path", ""),
                "checkpoint_hash": "N/A",
                "seed": config.get("seed", 42),
                "episodes": config.get("benchmark_episodes", 50),
                "mortality": metrics.get("mortality_rate"),
                "mortality_std": None,
                "result_file": str(run_dir / "summary.json"),
                "git_commit": git_commit(),
                "config_hash": config_hash(config),
                "timestamp": ts,
            })
    return canonical, registry


def build_registry() -> Dict[str, Any]:
    all_canonical: List[Dict] = []
    all_registry: List[Dict] = []

    main_track = _latest_run("neurips_main_track")
    if main_track:
        c, r = extract_main_track_rows(main_track)
        all_canonical.extend(c)
        all_registry.extend(r)

    for prefix, etype in [
        ("multiseed", "multiseed"),
        ("safety_ablation", "safety_ablation"),
        ("resource_constraints", "resource_constraints"),
        ("observation_constraints", "observation_constraints"),
        ("distribution_shift", "distribution_shift"),
        ("component_ablation", "component_ablation"),
    ]:
        run = _latest_run(prefix)
        if run:
            c, r = extract_flat_study(run, etype)
            all_canonical.extend(c)
            all_registry.extend(r)

    CANONICAL_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(CANONICAL_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(all_canonical)

    reg_fields = [
        "experiment_id", "experiment_type", "model", "condition",
        "training_config", "eval_config", "checkpoint", "checkpoint_hash",
        "seed", "episodes", "mortality", "mortality_std",
        "result_file", "git_commit", "config_hash", "timestamp",
    ]
    with open(REGISTRY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=reg_fields)
        writer.writeheader()
        writer.writerows(all_registry)

    payload = {
        "generated": datetime.now().isoformat(),
        "git_commit": git_commit(),
        "canonical_csv": str(CANONICAL_CSV.relative_to(ROOT)),
        "n_rows": len(all_canonical),
        "n_experiments": len(all_registry),
        "primary_benchmark": main_track.name if main_track else None,
        "entries": all_registry,
    }
    REGISTRY_JSON.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return payload


def get_primary_table() -> Dict[str, Dict[str, float]]:
    registry = _load_json(REGISTRY_JSON)
    if not registry:
        build_registry()
        registry = _load_json(REGISTRY_JSON)
    table: Dict[str, Dict[str, float]] = {}
    for entry in registry.get("entries", []):
        if entry.get("experiment_type") != "neurips_main_track":
            continue
        cond = entry["condition"]
        model = entry["model"]
        if entry.get("mortality") is None:
            continue
        table.setdefault(cond, {})[model] = float(entry["mortality"])
    return table
