"""Pytest configuration."""

import sys
from pathlib import Path

# Ensure ELIXER package root is on path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
