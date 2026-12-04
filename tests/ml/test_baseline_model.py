from __future__ import annotations

import pickle
from pathlib import Path

import pytest

from ml.temporal.baseline import (
    _euclidean_distance,
    _fit_centroid_classifier,
    _fit_mean_regressor,
    _iter_windows,
    _load_cache,
    _load_config,
    _predict_centroid_classifier,
    _resolve_windows,
    _summarize_results,
)


def test_fit_centroid_classifier_computes_means_and_skips_unlabeled() -> None:
    examples = [
        {"virality_class": 0, "feature_vector": [0.0, 0.0]},
        {"virality_class": 0, "feature_vector": [2.0, 2.0]},
        {"virality_class": 1, "feature_vector": [10.0, 10.0]},
        {"virality_class": None, "feature_vector": [99.0, 99.0]},
    ]
    model = _fit_centroid_classifier(examples, n_classes=3)
    assert model["centroids"][0] == [1.0, 1.0]
    assert model["centroids"][1] == [10.0, 10.0]
    assert 2 not in model["centroids"]
    assert model["feature_dim"] == 2


def test_predict_centroid_classifier_returns_nearest_centroid() -> None:
    model = {
        "centroids": {0: [0.0, 0.0], 1: [10.0, 10.0], 2: [20.0, 20.0]},
        "n_classes": 3,
        "feature_dim": 2,
    }
    pred, proba = _predict_centroid_classifier(model, [11.0, 11.0])
    assert pred == 1
    assert len(proba) == 3
    assert sum(proba) == pytest.approx(1.0)
    assert proba[1] > proba[0] and proba[1] > proba[2]


def test_predict_centroid_classifier_zero_classes_returns_empty() -> None:
    pred, proba = _predict_centroid_classifier(
        {"centroids": {}, "n_classes": 0, "feature_dim": 0}, [1.0]
    )
    assert pred == 0
    assert proba == []


def test_predict_centroid_classifier_missing_centroid_gets_zero_similarity() -> None:
    model = {"centroids": {0: [0.0, 0.0]}, "n_classes": 3, "feature_dim": 2}
    pred, proba = _predict_centroid_classifier(model, [5.0, 5.0])
    assert pred == 0
    assert proba[1] == 0.0
    assert proba[2] == 0.0


def test_fit_mean_regressor_returns_mean_and_zero_for_empty() -> None:
    examples = [
        {"time_to_peak_hours": 1.0},
        {"time_to_peak_hours": 3.0},
    ]
    assert _fit_mean_regressor(examples) == 2.0
    assert _fit_mean_regressor([]) == 0.0


def test_euclidean_distance_and_length_mismatch() -> None:
    assert _euclidean_distance([0.0, 0.0], [3.0, 4.0]) == pytest.approx(5.0)
    with pytest.raises(ValueError, match="mismatch"):
        _euclidean_distance([1.0], [1.0, 2.0])


def test_summarize_results_groups_by_window_and_averages_metrics() -> None:
    results = [
        {"window_type": "time", "window_value": 30,
         "metrics": {"macro_f1": 0.5, "accuracy": 0.6, "mae": 1.0, "ece": 0.1}},
        {"window_type": "time", "window_value": 30,
         "metrics": {"macro_f1": 0.7, "accuracy": 0.8, "mae": 2.0, "ece": 0.3}},
        {"window_type": "time", "window_value": 60,
         "metrics": {"macro_f1": 0.9, "accuracy": 0.9, "mae": 3.0, "ece": 0.5}},
    ]
    summary = _summarize_results(results)
    assert len(summary) == 2
    assert summary[0]["window_type"] == "time"
    assert summary[0]["window_value"] == 30
    assert summary[0]["macro_f1"] == pytest.approx(0.6)
    assert summary[0]["accuracy"] == pytest.approx(0.7)
    assert summary[0]["mae"] == pytest.approx(1.5)
    assert summary[0]["ece"] == pytest.approx(0.2)
    assert summary[0]["splits"] == 2


def test_iter_windows_yields_time_then_count() -> None:
    assert list(_iter_windows([30, 60], [10])) == [("time", 30), ("time", 60), ("count", 10)]


def test_resolve_windows_prefers_explicit_args() -> None:
    tw, cw = _resolve_windows(Path("missing.yaml"), time_windows=[5], count_windows=[7])
    assert tw == [5]
    assert cw == [7]


def test_resolve_windows_falls_back_to_defaults(tmp_path: Path) -> None:
    tw, cw = _resolve_windows(tmp_path / "nope.yaml", time_windows=None, count_windows=None)
    assert tw == [30, 60, 120]
    assert cw == [10, 25, 50]


def test_resolve_windows_reads_early_window_config(tmp_path: Path) -> None:
    cfg = tmp_path / "ml.yaml"
    cfg.write_text(
        "early_window:\n  time_minutes: [15]\n  interaction_counts: [20]\n",
        encoding="utf-8",
    )
    tw, cw = _resolve_windows(cfg, time_windows=None, count_windows=None)
    assert tw == [15]
    assert cw == [20]


def test_load_config_missing_file_returns_empty(tmp_path: Path) -> None:
    assert _load_config(tmp_path / "missing.yaml") == {}


def test_load_config_reads_yaml(tmp_path: Path) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("a: 1\n", encoding="utf-8")
    assert _load_config(cfg) == {"a": 1}


def test_load_cache_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "cache.pkl"
    data = [{"thread_id": "t1"}]
    with path.open("wb") as handle:
        pickle.dump(data, handle)
    assert _load_cache(path) == data


def test_load_cache_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _load_cache(tmp_path / "nope.pkl")
