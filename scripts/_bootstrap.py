"""Local script bootstrap for capstone package imports."""
from __future__ import annotations

import sys
from pathlib import Path


def bootstrap_src() -> None:
    # Ensure imports like `ml.temporal.baseline` resolve when running scripts directly.
    capstone_root = Path(__file__).resolve().parents[1]
    capstone_path = str(capstone_root)
    if capstone_path not in sys.path:
        sys.path.insert(0, capstone_path)
