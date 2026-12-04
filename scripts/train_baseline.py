"""Train baseline model."""
from __future__ import annotations

from pathlib import Path

from _bootstrap import bootstrap_src

bootstrap_src()

from ml.temporal.baseline import train_baseline


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    train_baseline(
        cache_path=repo_root / "data" / "processed" / "pheme_cache.pkl",
        output_path=repo_root / "data" / "processed" / "baseline_metrics.json",
        config_path=repo_root / "config" / "ml_default.yaml",
    )


if __name__ == "__main__":
    main()
