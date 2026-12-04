"""Stronger classifiers on the baseline handcrafted features (research).

Motivation: the TGN (pure graph 0.17-0.19; +handcrafted hybrid 0.259) stays
below the nearest-centroid baseline (0.489). This script asks the honest next
question -- does a stronger *tabular* model on the SAME feature vectors beat
the centroid, on identical LOEO folds?

It is read-only w.r.t. production: separate artifact, no change to
`data/processed/baseline_metrics.json`, no promotion. Keep-worthy only if a
model beats the centroid; otherwise record the null result.

Usage:
    .venv311\\Scripts\\python.exe -u scripts/baseline_stronger.py
    ... --models centroid,logistic            # fast
    ... --models centroid,logistic,gb         # adds histogram gradient boosting
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from _bootstrap import bootstrap_src

bootstrap_src()

from ml.data.baseline_dataset import build_baseline_examples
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

LOGGER = logging.getLogger("baseline_stronger")

N_CLASSES = 3


def _fit_predict_logistic(train_examples: list[dict], test_examples: list[dict]) -> tuple[list[int], list[list[float]]]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x_train, y_train = _xy(train_examples)
    x_test, _ = _xy(test_examples)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=7),
    )
    model.fit(x_train, y_train)
    proba = model.predict_proba(x_test)
    preds = [int(row.argmax()) for row in proba]
    return preds, [[float(v) for v in row] for row in proba]


def _fit_predict_gb(train_examples: list[dict], test_examples: list[dict]) -> tuple[list[int], list[list[float]]]:
    from sklearn.ensemble import HistGradientBoostingClassifier

    x_train, y_train = _xy(train_examples)
    x_test, _ = _xy(test_examples)
    model = HistGradientBoostingClassifier(max_iter=200, random_state=7)
    model.fit(x_train, y_train)
    proba = model.predict_proba(x_test)
    preds = [int(row.argmax()) for row in proba]
    return preds, [[float(v) for v in row] for row in proba]


def _fit_predict_centroid(train_examples: list[dict], test_examples: list[dict]) -> tuple[list[int], list[list[float]]]:
    classifier = _fit_centroid_classifier(train_examples, n_classes=N_CLASSES)
    preds: list[int] = []
    proba_rows: list[list[float]] = []
    for example in test_examples:
        pred, proba = _predict_centroid_classifier(classifier, example["feature_vector"])
        preds.append(pred)
        proba_rows.append([float(v) for v in proba])
    return preds, proba_rows


MODELS = {
    "centroid": _fit_predict_centroid,
    "logistic": _fit_predict_logistic,
    "gb": _fit_predict_gb,
}


def _xy(examples: list[dict]) -> tuple[list[list[float]], list[int]]:
    x: list[list[float]] = []
    y: list[int] = []
    for example in examples:
        if example.get("virality_class") is None:
            continue
        x.append([float(v) for v in example["feature_vector"]])
        y.append(int(example["virality_class"]))
    return x, y


def run(
    *,
    cache_path: Path,
    output_path: Path,
    config_path: Path,
    models: list[str],
) -> dict:
    time_windows, count_windows = _resolve_windows(
        config_path, time_windows=None, count_windows=None
    )
    threads = _load_cache(cache_path)
    labeled = assign_virality_bins(threads)
    splits = build_loeo_splits(labeled)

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
            y_pred_reg = [0.0] * len(valid_test)  # regressor out of scope here

            for model_name in models:
                preds, proba = MODELS[model_name](train_examples, valid_test)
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
                "%s | %s=%s | %s",
                split["held_out_event"],
                window_type,
                window_value,
                " ".join(
                    f"{m}={results[-len(models) + i]['metrics']['macro_f1']:.3f}"
                    for i, m in enumerate(models)
                ),
            )

    summary: dict[str, list[dict]] = {}
    for model_name in models:
        summary[model_name] = _summarize_results(
            [r for r in results if r["model"] == model_name]
        )

    report = {
        "config": {
            "cache_path": str(cache_path),
            "time_windows": time_windows,
            "count_windows": count_windows,
            "models": models,
        },
        "results": results,
        "summary": summary,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOGGER.info("Wrote %s", output_path)
    return report


def _print_comparison(report: dict) -> None:
    summary = report["summary"]
    models = report["config"]["models"]
    print("\n=== per-window mean macro-F1 ===")
    header = f"{'window':>12} | " + " | ".join(f"{m:>9}" for m in models)
    print(header)
    print("-" * len(header))
    windows = [(s["window_type"], s["window_value"]) for s in summary[models[0]]]
    for idx, (wtype, wval) in enumerate(windows):
        cells = []
        for m in models:
            cells.append(f"{summary[m][idx]['macro_f1']:>9.3f}")
        print(f"{wtype + '=' + str(wval):>12} | " + " | ".join(cells))
    print("\n=== overall mean macro-F1 ===")
    for m in models:
        vals = [s["macro_f1"] for s in summary[m]]
        print(f"  {m:>9}: {sum(vals) / len(vals):.4f}")
    best = max(models, key=lambda m: sum(s["macro_f1"] for s in summary[m]) / len(summary[m]))
    print(f"\nBest overall: {best} (centroid reference = 0.489)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    repo_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--cache-path", default=str(repo_root / "data" / "processed" / "pheme_cache.pkl"))
    parser.add_argument("--output-path", default=str(repo_root / "data" / "processed" / "baseline_stronger_metrics.json"))
    parser.add_argument("--config-path", default=str(repo_root / "config" / "ml_default.yaml"))
    parser.add_argument("--models", default="centroid,logistic", help="comma list from: centroid,logistic,gb")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in MODELS:
            raise SystemExit(f"Unknown model '{m}'. Choose from {sorted(MODELS)}")

    report = run(
        cache_path=Path(args.cache_path),
        output_path=Path(args.output_path),
        config_path=Path(args.config_path),
        models=models,
    )
    _print_comparison(report)


if __name__ == "__main__":
    main()
