"""Tests for the calibration / conformal / selective-evaluation module."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from models.calibration import (
    CLASSES,
    accuracy_at_coverage,
    average_set_size,
    brier_score,
    classwise_ece,
    conformal_coverage,
    conformal_quantile,
    conformal_set,
    coverage_at_accuracy,
    derive_verdict,
    evaluate,
    expected_calibration_error,
    fit_logistic_calibrator,
    fit_temperature,
    risk_coverage_curve,
    softmax,
)


def _perfect_probs(labels):
    matrix = np.full((len(labels), 3), 0.0)
    matrix[np.arange(len(labels)), labels] = 1.0
    return matrix


def test_softmax_rows_sum_to_one():
    probs = softmax([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_ece_is_zero_for_perfect_predictions():
    labels = [0, 1, 2, 0, 1, 2]
    probs = _perfect_probs(labels)
    result = expected_calibration_error(probs, labels)
    assert result["ece"] == 0.0


def test_ece_detects_overconfidence():
    # Two samples, both predicted FAKE with confidence 1.0; one is wrong.
    probs = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    labels = ["FAKE", "REAL"]
    result = expected_calibration_error(probs, labels, n_bins=5)
    assert result["ece"] == 0.5


def test_brier_score_perfect_and_uniform():
    labels = [0, 1, 2]
    assert brier_score(_perfect_probs(labels), labels) == 0.0
    uniform = np.full((3, 3), 1.0 / 3.0)
    assert brier_score(uniform, labels) > 0.5


def test_risk_coverage_prefers_confident_correct_predictions():
    # Five correct at confidence 0.9, five wrong at confidence 0.1.
    probs = np.array([[0.9, 0.05, 0.05]] * 5 + [[0.05, 0.9, 0.05]] * 5)
    labels = [0] * 5 + [2] * 5
    curve = risk_coverage_curve(probs, labels)
    assert curve["selective_accuracy"][0] == 1.0
    assert curve["aurc"] < 0.5
    assert coverage_at_accuracy(curve, 0.95) <= 0.5
    assert accuracy_at_coverage(curve, 0.5) == 1.0


def test_conformal_lac_covers_the_true_label():
    rng = np.random.default_rng(7)
    labels = rng.integers(0, 3, size=300)
    probs = rng.dirichlet([2.0, 2.0, 2.0], size=300)
    qhat = conformal_quantile(probs, labels, alpha=0.10)
    coverage = conformal_coverage(probs, labels, qhat)
    assert 0.80 <= coverage <= 1.0


def test_conformal_set_and_derived_verdict():
    ambiguous = [0.34, 0.33, 0.33]
    verdict = derive_verdict(ambiguous, qhat=0.90)
    assert verdict["label"] == "UNVERIFIED"
    assert len(verdict["conformal_set"]) > 1
    assert verdict["abstain_reason"] in {"ambiguous_claim", "low_evidence"}

    confident = [0.99, 0.005, 0.005]
    verdict = derive_verdict(confident, qhat=0.05)
    assert verdict["label"] == "FAKE"
    assert verdict["conformal_set"] == ["FAKE"]


def test_temperature_scaling_does_not_increase_nll():
    rng = np.random.default_rng(3)
    labels = rng.integers(0, 3, size=120)
    logits = rng.normal(size=(120, 3)) * 3.0
    probs = softmax(logits)
    before = float(-np.mean(np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0))))
    fitted = fit_temperature(logits, labels)
    assert fitted["nll"] <= before + 1e-9
    assert fitted["temperature"] > 0


def test_classwise_ece_returns_each_class():
    labels = [0, 1, 2, 0, 1, 2]
    probs = _perfect_probs(labels)
    result = classwise_ece(probs, labels)
    assert set(result) == set(CLASSES)
    assert all(value == 0.0 for value in result.values())


def test_evaluate_bundle_is_json_safe():
    labels = [0, 1, 2, 0, 1, 2]
    probs = _perfect_probs(labels)
    result = evaluate(probs, labels)
    assert result["n"] == 6
    assert 0.0 <= result["conformal_coverage"] <= 1.0
    assert result["mean_set_size"] >= 1.0
    assert average_set_size(conformal_set(probs, 0.0)) == 1.0


def test_logistic_calibrator_probabilities():
    rng = np.random.default_rng(11)
    labels = rng.integers(0, 3, size=90)
    features = rng.normal(size=(90, 3))
    model = fit_logistic_calibrator(features, labels)
    probs = model.predict_proba(features)
    assert probs.shape == (90, 3)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_evaluate_cli_demo_runs(tmp_path):
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "calibration.json"
    result = subprocess.run(
        [sys.executable, str(root / "scripts/evaluate_calibration.py"), "--demo", "--output", str(output)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["n"] == 12
    assert 0.0 <= report["conformal_coverage"] <= 1.0
