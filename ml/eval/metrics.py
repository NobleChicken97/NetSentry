"""Metrics for classification and regression."""
from __future__ import annotations

from typing import Iterable


def compute_metrics(
    *,
    y_true_class: Iterable[int],
    y_pred_class: Iterable[int],
    y_true_reg: Iterable[float] | None = None,
    y_pred_reg: Iterable[float] | None = None,
    y_pred_proba: Iterable[list[float]] | None = None,
    n_classes: int = 3,
    n_bins: int = 10,
) -> dict:
    """Compute Macro-F1, accuracy, MAE, and calibration metrics."""
    y_true = list(y_true_class)
    y_pred = list(y_pred_class)

    accuracy = _accuracy(y_true, y_pred)
    macro_f1 = _macro_f1(y_true, y_pred, n_classes)
    mae = _mae(y_true_reg, y_pred_reg)
    ece = _expected_calibration_error(y_true, y_pred_proba, n_bins) if y_pred_proba else None

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "mae": mae,
        "ece": ece,
    }


def _accuracy(y_true: list[int], y_pred: list[int]) -> float:
    if not y_true:
        return 0.0
    correct = sum(1 for truth, pred in zip(y_true, y_pred, strict=True) if truth == pred)
    return correct / len(y_true)


def _macro_f1(y_true: list[int], y_pred: list[int], n_classes: int) -> float:
    if n_classes <= 0:
        return 0.0
    f1_scores = [_f1_for_class(y_true, y_pred, class_id) for class_id in range(n_classes)]
    return sum(f1_scores) / n_classes


def _f1_for_class(y_true: list[int], y_pred: list[int], class_id: int) -> float:
    tp = sum(1 for truth, pred in zip(y_true, y_pred, strict=True) if truth == class_id and pred == class_id)
    fp = sum(1 for truth, pred in zip(y_true, y_pred, strict=True) if truth != class_id and pred == class_id)
    fn = sum(1 for truth, pred in zip(y_true, y_pred, strict=True) if truth == class_id and pred != class_id)

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _mae(y_true_reg: Iterable[float] | None, y_pred_reg: Iterable[float] | None) -> float:
    if y_true_reg is None or y_pred_reg is None:
        return 0.0
    y_true = list(y_true_reg)
    y_pred = list(y_pred_reg)
    if not y_true:
        return 0.0
    return sum(abs(truth - pred) for truth, pred in zip(y_true, y_pred, strict=True)) / len(y_true)


def _expected_calibration_error(
    y_true: list[int],
    y_pred_proba: Iterable[list[float]] | None,
    n_bins: int,
) -> float:
    if y_pred_proba is None:
        return 0.0
    probs = list(y_pred_proba)
    if not probs or n_bins <= 0:
        return 0.0

    bin_totals = [0 for _ in range(n_bins)]
    bin_correct = [0 for _ in range(n_bins)]
    bin_confidence = [0.0 for _ in range(n_bins)]

    for truth, prob in zip(y_true, probs, strict=True):
        if not prob:
            continue
        confidence = max(prob)
        pred = prob.index(confidence)
        bin_index = min(n_bins - 1, int(confidence * n_bins))
        bin_totals[bin_index] += 1
        bin_correct[bin_index] += 1 if pred == truth else 0
        bin_confidence[bin_index] += confidence

    total = sum(bin_totals)
    if total == 0:
        return 0.0

    ece = 0.0
    for count, correct, confidence_sum in zip(bin_totals, bin_correct, bin_confidence, strict=True):
        if count == 0:
            continue
        accuracy = correct / count
        avg_conf = confidence_sum / count
        ece += abs(accuracy - avg_conf) * (count / total)
    return ece
