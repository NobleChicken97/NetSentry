"""Baseline temporal GNN placeholder."""
from __future__ import annotations

import json
import logging
import math
import pickle
from pathlib import Path
from typing import Iterable

from ml.data.baseline_dataset import build_baseline_examples
from ml.eval.loeo import build_loeo_splits
from ml.eval.metrics import compute_metrics
from ml.eval.virality import assign_virality_bins

LOGGER = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_PATH = _REPO_ROOT / "data/processed/pheme_cache.pkl"
DEFAULT_OUTPUT_PATH = _REPO_ROOT / "data/processed/baseline_metrics.json"
DEFAULT_CONFIG_PATH = _REPO_ROOT / "config/ml_default.yaml"
DEFAULT_TIME_WINDOWS = [30, 60, 120]
DEFAULT_COUNT_WINDOWS = [10, 25, 50]


def train_baseline(
    *,
    cache_path: Path | str = DEFAULT_CACHE_PATH,
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    time_windows: list[int] | None = None,
    count_windows: list[int] | None = None,
) -> dict:
    """Train the baseline model and write LOEO metrics."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")
    cache_path = Path(cache_path)
    output_path = Path(output_path)
    config_path = Path(config_path)

    time_windows, count_windows = _resolve_windows(
        config_path,
        time_windows=time_windows,
        count_windows=count_windows,
    )

    threads = _load_cache(cache_path)
    labeled_threads = assign_virality_bins(threads)
    splits = build_loeo_splits(labeled_threads)

    results: list[dict] = []
    for split in splits:
        for window_type, window_value in _iter_windows(time_windows, count_windows):
            train_examples = build_baseline_examples(
                split["train"],
                window_type=window_type,
                window_value=window_value,
            )
            test_examples = build_baseline_examples(
                split["test"],
                window_type=window_type,
                window_value=window_value,
            )

            classifier = _fit_centroid_classifier(train_examples, n_classes=3)
            regressor = _fit_mean_regressor(train_examples)

            valid_examples = [ex for ex in test_examples if ex.get("virality_class") is not None]
            y_true_class = [int(ex["virality_class"]) for ex in valid_examples]
            y_pred_class: list[int] = []
            y_pred_proba: list[list[float]] = []
            y_true_reg: list[float] = []
            y_pred_reg: list[float] = []

            for example in valid_examples:
                pred_class, proba = _predict_centroid_classifier(classifier, example["feature_vector"])
                y_pred_class.append(pred_class)
                y_pred_proba.append(proba)
                y_true_reg.append(float(example.get("time_to_peak_hours", 0.0)))
                y_pred_reg.append(regressor)

            metrics = compute_metrics(
                y_true_class=y_true_class,
                y_pred_class=y_pred_class,
                y_true_reg=y_true_reg,
                y_pred_reg=y_pred_reg,
                y_pred_proba=y_pred_proba,
                n_classes=3,
            )

            results.append(
                {
                    "held_out_event": split["held_out_event"],
                    "window_type": window_type,
                    "window_value": window_value,
                    "train_count": len(train_examples),
                    "test_count": len(test_examples),
                    "metrics": metrics,
                }
            )
            LOGGER.info(
                "Split %s | %s=%s | Macro-F1 %.3f | Acc %.3f | MAE %.3f",
                split["held_out_event"],
                window_type,
                window_value,
                metrics["macro_f1"],
                metrics["accuracy"],
                metrics["mae"],
            )

    summary = _summarize_results(results)
    report = {
        "config": {
            "cache_path": str(cache_path),
            "time_windows": time_windows,
            "count_windows": count_windows,
        },
        "results": results,
        "summary": summary,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOGGER.info("Wrote metrics report to %s", output_path)
    return report


def _load_cache(cache_path: Path) -> list[dict]:
    if not cache_path.exists():
        raise FileNotFoundError(f"Cache not found: {cache_path}")
    with cache_path.open("rb") as cache_file:
        return pickle.load(cache_file)


def _resolve_windows(
    config_path: Path,
    *,
    time_windows: list[int] | None,
    count_windows: list[int] | None,
) -> tuple[list[int], list[int]]:
    resolved_time = list(time_windows) if time_windows else []
    resolved_count = list(count_windows) if count_windows else []

    if resolved_time and resolved_count:
        return resolved_time, resolved_count

    config = _load_config(config_path)
    early_window = config.get("early_window", {}) if isinstance(config, dict) else {}
    resolved_time = resolved_time or list(early_window.get("time_minutes", DEFAULT_TIME_WINDOWS))
    resolved_count = resolved_count or list(early_window.get("interaction_counts", DEFAULT_COUNT_WINDOWS))
    return resolved_time, resolved_count


def _load_config(config_path: Path) -> dict:
    if not config_path.exists():
        return {}
    try:
        import yaml
    except ImportError:
        return {}
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return data or {}


def _iter_windows(time_windows: Iterable[int], count_windows: Iterable[int]) -> Iterable[tuple[str, int]]:
    for minutes in time_windows:
        yield "time", int(minutes)
    for count in count_windows:
        yield "count", int(count)


def _fit_centroid_classifier(examples: Iterable[dict], n_classes: int) -> dict:
    sums: dict[int, list[float]] = {}
    counts: dict[int, int] = {}
    feature_dim = None

    for example in examples:
        class_id = example.get("virality_class")
        if class_id is None:
            continue
        vector = [float(value) for value in example.get("feature_vector", [])]
        if feature_dim is None:
            feature_dim = len(vector)
        if class_id not in sums:
            sums[class_id] = [0.0 for _ in range(feature_dim or 0)]
            counts[class_id] = 0
        sums[class_id] = [s + v for s, v in zip(sums[class_id], vector, strict=False)]
        counts[class_id] += 1

    centroids: dict[int, list[float]] = {}
    for class_id, total in sums.items():
        if counts[class_id] == 0:
            continue
        centroids[class_id] = [value / counts[class_id] for value in total]

    return {
        "centroids": centroids,
        "n_classes": n_classes,
        "feature_dim": feature_dim or 0,
    }


def _predict_centroid_classifier(model: dict, vector: list[float]) -> tuple[int, list[float]]:
    centroids: dict[int, list[float]] = model.get("centroids", {})
    n_classes = int(model.get("n_classes", 0))
    if n_classes <= 0:
        return 0, []

    similarities: list[float] = []
    for class_id in range(n_classes):
        centroid = centroids.get(class_id)
        if centroid is None:
            similarities.append(0.0)
            continue
        distance = _euclidean_distance(vector, centroid)
        similarities.append(1.0 / (distance + 1e-6))

    total = sum(similarities)
    if total == 0:
        probabilities = [1.0 / n_classes for _ in range(n_classes)]
    else:
        probabilities = [value / total for value in similarities]
    pred_class = int(max(range(n_classes), key=lambda idx: probabilities[idx]))
    return pred_class, probabilities


def _fit_mean_regressor(examples: Iterable[dict]) -> float:
    values = [float(ex.get("time_to_peak_hours", 0.0)) for ex in examples]
    if not values:
        return 0.0
    return sum(values) / len(values)


def _euclidean_distance(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Feature vector length mismatch")
    return math.sqrt(sum((a - r) ** 2 for a, r in zip(left, right, strict=False)))


def _summarize_results(results: Iterable[dict]) -> list[dict]:
    buckets: dict[tuple[str, int], list[dict]] = {}
    for result in results:
        key = (result["window_type"], int(result["window_value"]))
        buckets.setdefault(key, []).append(result)

    summary: list[dict] = []
    for (window_type, window_value), items in sorted(buckets.items()):
        metrics = [item["metrics"] for item in items]
        summary.append(
            {
                "window_type": window_type,
                "window_value": window_value,
                "macro_f1": _mean([metric["macro_f1"] for metric in metrics]),
                "accuracy": _mean([metric["accuracy"] for metric in metrics]),
                "mae": _mean([metric["mae"] for metric in metrics]),
                "ece": _mean([metric["ece"] for metric in metrics if metric.get("ece") is not None]),
                "splits": len(items),
            }
        )
    return summary


def _mean(values: Iterable[float]) -> float:
    values_list = [float(value) for value in values]
    if not values_list:
        return 0.0
    return sum(values_list) / len(values_list)
