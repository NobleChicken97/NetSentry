"""Regression checks for directly executable research scripts."""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"


@pytest.mark.parametrize(
    "script_name",
    [
        "build_cache.py",
        "run_coordination.py",
        "train_baseline.py",
        "train_tgn.py",
        "benchmark_temporal.py",
        "baseline_stronger.py",
        "run_supervised.py",
    ],
)
def test_research_cli_imports_without_legacy_namespace(monkeypatch, script_name: str) -> None:
    """Loading a CLI must not require the deleted ``netsentry`` package."""
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    monkeypatch.syspath_prepend(str(PROJECT_ROOT))
    sys.modules.pop("_bootstrap", None)

    namespace = runpy.run_path(str(SCRIPTS_DIR / script_name), run_name="research_cli_test")

    assert callable(namespace["main"])


def test_temporal_training_uses_a_committed_ml_config() -> None:
    from ml.temporal import baseline, tgn

    expected = PROJECT_ROOT / "config" / "ml_default.yaml"
    assert expected.exists()
    assert expected == baseline.DEFAULT_CONFIG_PATH
    assert expected == tgn.DEFAULT_CONFIG_PATH


def test_run_entrypoint_does_not_reference_removed_streamlit_dashboard() -> None:
    content = (PROJECT_ROOT / "run.py").read_text(encoding="utf-8")
    assert "dashboard/streamlit_app.py" not in content
