"""Train + benchmark the virality-risk classifier (research surface).

Two outputs:
  1. `models/trained/virality_logistic.joblib` -- one logistic pipeline per
     early window, fit on ALL labelled threads. Served by
     `ml/temporal/virality.py` (live cascade endpoint).
  2. `data/processed/virality_benchmark.json` -- LOEO benchmark (logistic vs
     nearest-centroid) on identical folds, read by the /evaluator panel.

Honesty: predicts VIRALITY class (event-relative tertiles), not truthfulness.
Reuses the exact folds/features used by `scripts/baseline_stronger.py` so the
committed numbers match that run (logistic 0.690 vs centroid 0.3935).

Usage:
    .venv311\\Scripts\\python.exe -u scripts/train_virality_model.py
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from _bootstrap import bootstrap_src

bootstrap_src()

from ml.data.baseline_dataset import build_baseline_examples
from ml.data.features import FEATURE_NAMES
from ml.eval.loeo import build_loeo_splits
from ml.eval.metrics import compute_metrics
from ml.eval.virality import assign_virality_bins
from ml.temporal.baseline import (
    _fit_centroid_classifier,
    _iter_windows,
    _load_cache,
    _predict_centroid_classifier,
    _resolve_windows,
    _summarize_results,
)

LOGGER = logging.getLogger("train_virality_model")

N_CLASSES = 3
MODEL_NAME = "logistic"


def _xy(examples: list[dict]) -> tuple[list[list[float]], list[int]]:
    x: list[list[float]] = []
    y: list[int] = []
    for example in examples:
        if example.get("virality_class") is None:
            continue
        x.append([float(v) for v in example["feature_vector"]])
        y.append(int(example["virality_class"]))
    return x, y


def _make_logistic():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=7))


def _fit_final_logistic(examples: list[dict]):
    x_train, y_train = _xy(examples)
    model = _make_logistic()
    model.fit(x_train, y_train)
    return model


def _predict_logistic(model, test_examples: list[dict]) -> tuple[list[int], list[list[float]]]:
    x_test, _ = _xy(test_examples)
    proba = model.predict_proba(x_test)
    preds = [int(row.argmax()) for row in proba]
    return preds, [[float(v) for v in row] for row in proba]


def _predict_centroid(train_examples: list[dict], test_examples: list[dict]) -> tuple[list[int], list[list[float]]]:
    classifier = _fit_centroid_classifier(train_examples, n_classes=N_CLASSES)
    preds: list[int] = []
    proba_rows: list[list[float]] = []
    for example in test_examples:
        pred, proba = _predict_centroid_classifier(classifier, example["feature_vector"])
        preds.append(pred)
        proba_rows.append([float(v) for v in proba])
    return preds, proba_rows


def _benchmark(labeled_threads: list[dict], time_windows: list[int], count_windows: list[int]) -> dict:
    splits = build_loeo_splits(labeled_threads)
    results: list[dict] = []
    for split in splits:
        for window_type, window_value in _iter_windows(time_windows, count_windows):
            train_examples = build_baseline_examples(
                split["train"], window_type=window_type, window_value=window_value
            )
            test_examples = build_baseline_examples(
                split["test"], window_type=window_type, window_value=window_value
            )
            valid_test = [ex for ex in test_examples if ex.get("virality_class") is not None]
            y_true = [int(ex["virality_class"]) for ex in valid_test]
            y_true_reg = [float(ex.get("time_to_peak_hours", 0.0)) for ex in valid_test]
            y_pred_reg = [0.0] * len(valid_test)

            centroid_preds, centroid_proba = _predict_centroid(train_examples, valid_test)
            logreg = _make_logistic()
            x_train, y_train = _xy(train_examples)
            # guard: some folds may have <2 classes in train; fall back gracefully
            if len(set(y_train)) < 2:
                logistic_preds, logistic_proba = centroid_preds, centroid_proba
            else:
                logreg.fit(x_train, y_train)
                logistic_preds, logistic_proba = _predict_logistic(logreg, valid_test)

            for model_name, preds, proba in (
                ("centroid", centroid_preds, centroid_proba),
                (MODEL_NAME, logistic_preds, logistic_proba),
            ):
                metrics = compute_metrics(
                    y_true_class=y_true,
                    y_pred_class=preds,
                    y_true_reg=y_true_reg,
                    y_pred_reg=y_pred_reg,
                    y_pred_proba=proba,
                    n_classes=N_CLASSES,
                )
                results.append(
                    {
                        "model": model_name,
                        "held_out_event": split["held_out_event"],
                        "window_type": window_type,
                        "window_value": window_value,
                        "train_count": len(train_examples),
                        "test_count": len(valid_test),
                        "metrics": metrics,
                    }
                )
            LOGGER.info(
                "LOEO %s | %s=%s done",
                split["held_out_event"],
                window_type,
                window_value,
            )

    summary = {
        model_name: _summarize_results([r for r in results if r["model"] == model_name])
        for model_name in ("centroid", MODEL_NAME)
    }
    return {"results": results, "summary": summary}


def run(
    *,
    cache_path: Path,
    model_path: Path,
    benchmark_path: Path,
    config_path: Path,
) -> dict:
    time_windows, count_windows = _resolve_windows(config_path, time_windows=None, count_windows=None)
    threads = _load_cache(cache_path)
    labeled = assign_virality_bins(threads)

    LOGGER.info("Benchmarking LOEO (centroid vs %s) on %d threads...", MODEL_NAME, len(labeled))
    benchmark = _benchmark(labeled, time_windows, count_windows)

    LOGGER.info("Fitting final %s models on all labelled threads...", MODEL_NAME)
    models: dict[str, object] = {}
    windows: list[list[object]] = []
    per_window_train: dict[str, int] = {}
    for window_type, window_value in _iter_windows(time_windows, count_windows):
        examples = build_baseline_examples(
            labeled, window_type=window_type, window_value=window_value
        )
        x_train, y_train = _xy(examples)
        key = f"{window_type}|{int(window_value)}"
        if len(set(y_train)) < 2:
            LOGGER.warning("Window %s has <2 classes in training; skipping", key)
            continue
        model = _make_logistic()
        model.fit(x_train, y_train)
        models[key] = model
        windows.append([window_type, int(window_value)])
        per_window_train[key] = len(x_train)

    import joblib

    artifact = {
        "model_name": MODEL_NAME,
        "feature_names": list(FEATURE_NAMES),
        "windows": windows,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training": {
            "threads": len(labeled),
            "per_window_train_count": per_window_train,
            "class_labels": ["low", "medium", "high"],
            "note": "Virality class (event-relative tertiles), not truthfulness.",
        },
        "models": models,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)
    LOGGER.info("Wrote model artifact %s (%d windows)", model_path, len(models))

    report = {
        "config": {
            "cache_path": str(cache_path),
            "time_windows": time_windows,
            "count_windows": count_windows,
            "models": ["centroid", MODEL_NAME],
            "trained_windows": list(windows),
        },
        "results": benchmark["results"],
        "summary": benchmark["summary"],
        "overall_mean_macro_f1": {
            name: _overall_mean(benchmark["summary"][name]) for name in benchmark["summary"]
        },
    }
    benchmark_path.parent.mkdir(parents=True, exist_ok=True)
    benchmark_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOGGER.info("Wrote benchmark %s", benchmark_path)
    return report


def _overall_mean(summary_rows: list[dict]) -> float:
    if not summary_rows:
        return 0.0
    return sum(float(row["macro_f1"]) for row in summary_rows) / len(summary_rows)


def _print(report: dict) -> None:
    overall = report["overall_mean_macro_f1"]
    print("\n=== overall mean macro-F1 (LOEO) ===")
    for name, value in overall.items():
        print(f"  {name:>9}: {value:.4f}")
    print("\ntrained windows:", ", ".join(f"{w[0]}={w[1]}" for w in report["config"]["trained_windows"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    repo_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--cache-path", default=str(repo_root / "data" / "processed" / "pheme_cache.pkl"))
    parser.add_argument("--model-path", default=str(repo_root / "models" / "trained" / "virality_logistic.joblib"))
    parser.add_argument("--benchmark-path", default=str(repo_root / "data" / "processed" / "virality_benchmark.json"))
    parser.add_argument("--config-path", default=str(repo_root / "config" / "ml_default.yaml"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")
    report = run(
        cache_path=Path(args.cache_path),
        model_path=Path(args.model_path),
        benchmark_path=Path(args.benchmark_path),
        config_path=Path(args.config_path),
    )
    _print(report)


if __name__ == "__main__":
    main()
