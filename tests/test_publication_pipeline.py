"""Tests for canonical publication pipeline."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_publication_reporter_import():
    from publication.reporter import PublicationReporter
    r = PublicationReporter(output_dir=str(ROOT / "publication" / "_test_out"))
    path = r.save_benchmark_table(
        {"a": {"mortality_rate": 0.5}, "b": {"mortality_rate": 0.6}}
    )
    assert Path(path).exists()


def test_format_p_value():
    from experiments.analysis.stats import format_p_value
    assert format_p_value(0.0) == "p < 0.001"
    assert format_p_value(0.0005) == "p < 0.001"
    assert "0.012" in format_p_value(0.0123)


def test_canonical_protocol_exists():
    path = ROOT / "config/protocols/main_track.yaml"
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert "seeds:" in text
    assert "rc_safe_ppo" in text


def test_generate_scorecard():
    from publication.generate_scorecard import generate_scorecard
    text = generate_scorecard()
    assert "8.1 / 10" in text or "COMPOSITE" in text
    assert "41.6" in text or "41.6%" in text
    assert "RC-Safe-PPO" in text
    from publication.registry import build_registry, CANONICAL_CSV, REGISTRY_JSON
    reg = build_registry()
    assert reg["n_rows"] > 0
    assert CANONICAL_CSV.exists()
    assert REGISTRY_JSON.exists()
