"""Tests for reproducibility and config."""

import json
import tempfile
from pathlib import Path

import pytest

from config.experiment import ELIXIRConfig
from reproducibility.seed import SeedManager, set_global_seed
import numpy as np


class TestReproducibility:
    def test_seed_manager(self):
        mgr = SeedManager(seed=42)
        mgr.set_all()
        a = np.random.random()
        mgr2 = SeedManager(seed=42)
        mgr2.set_all()
        b = np.random.random()
        assert a == b

    def test_config_roundtrip(self):
        cfg = ELIXIRConfig(seed=123, algorithm="adaptive_safe_ppo")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            cfg.save(str(path))
            loaded = ELIXIRConfig.from_json(str(path))
            assert loaded.seed == 123
            assert loaded.algorithm == "adaptive_safe_ppo"

    def test_config_to_dict(self):
        cfg = ELIXIRConfig()
        d = cfg.to_dict()
        assert "seed" in d
        assert "ablation" in d
