"""
Post-hoc calibration, conformal prediction, and selective-evaluation metrics
for the three NetSentry verdicts (FAKE / REAL / UNVERIFIED).

The module is deliberately dependency-light: numpy for the math, and an
optional scikit-learn logistic calibrator for feature-based calibration. It is
the evaluation core behind the review loop: given held-out probabilities and
labels, it answers three questions the current system cannot answer:

1. Are the probabilities calibrated?  (classwise ECE, Brier)
2. How much accuracy is retained as coverage drops?  (risk-coverage, AURC)
3. Can UNVERIFIED be derived from a conformal set instead of a fixed threshold?

All functions return plain Python floats/ints so the output is JSON-safe.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

CLASSES: tuple[str, ...] = ("FAKE", "REAL", "UNVERIFIED")
_CLASS_INDEX = {name: index for index, name in enumerate(CLASSES)}
_TRAPZ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def _as_index(labels: Sequence[str | int]) -> np.ndarray:
    """Map string or integer labels to the canonical 0/1/2 order."""
    return np.asarray(
        [_CLASS_INDEX[label] if isinstance(label, str) else int(label) for label in labels],
        dtype=int,
    )


def _validate_probs(probs: Iterable[Sequence[float]]) -> np.ndarray:
    matrix = np.asarray(probs, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != len(CLASSES):
        raise ValueError(f"probs must have shape (n, {len(CLASSES)})")
    if np.any(matrix < -1e-12):
        raise ValueError("probs must be non-negative")
    row_sums = matrix.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-6):
        raise ValueError("each probability row must sum to 1")
    return matrix


def softmax(logits: Iterable[Sequence[float]]) -> np.ndarray:
    values = np.asarray(logits, dtype=float)
    values = values - values.max(axis=1, keepdims=True)
    exp = np.exp(values)
    return exp / exp.sum(axis=1, keepdims=True)


def _binary_ece(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> dict:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rows = []
    total = len(correct)
    for index in range(n_bins):
        low, high = bins[index], bins[index + 1]
        if index == n_bins - 1:
            mask = (confidence >= low) & (confidence <= high)
        else:
            mask = (confidence >= low) & (confidence < high)
        count = int(mask.sum())
        if count == 0:
            rows.append(
                {"bin": [float(low), float(high)], "n": 0, "accuracy": None, "confidence": None, "gap": None}
            )
            continue
        accuracy = float(correct[mask].mean())
        average = float(confidence[mask].mean())
        gap = abs(accuracy - average)
        ece += count / total * gap
        rows.append(
            {
                "bin": [float(low), float(high)],
                "n": count,
                "accuracy": accuracy,
                "confidence": average,
                "gap": float(gap),
            }
        )
    return {"ece": float(ece), "bins": rows}


def expected_calibration_error(
    probs: Iterable[Sequence[float]], labels: Sequence[str | int], n_bins: int = 10
) -> dict:
    """Top-label ECE: bin by predicted confidence, compare accuracy to confidence."""
    matrix = _validate_probs(probs)
    truth = _as_index(labels)
    confidence = matrix.max(axis=1)
    predicted = matrix.argmax(axis=1)
    correct = (predicted == truth).astype(float)
    return _binary_ece(confidence, correct, n_bins)


def classwise_ece(
    probs: Iterable[Sequence[float]], labels: Sequence[str | int], n_bins: int = 10
) -> dict:
    """One-vs-rest ECE per class; a pooled ECE can hide a bad minority class."""
    matrix = _validate_probs(probs)
    truth = _as_index(labels)
    return {
        name: _binary_ece(matrix[:, index], (truth == index).astype(float), n_bins)["ece"]
        for index, name in enumerate(CLASSES)
    }


def brier_score(probs: Iterable[Sequence[float]], labels: Sequence[str | int]) -> float:
    matrix = _validate_probs(probs)
    truth = _as_index(labels)
    one_hot = np.eye(len(CLASSES))[truth]
    return float(np.mean(np.sum((matrix - one_hot) ** 2, axis=1)))


def risk_coverage_curve(
    probs: Iterable[Sequence[float]], labels: Sequence[str | int]
) -> dict:
    """Sort by confidence; report selective accuracy and risk at each coverage."""
    matrix = _validate_probs(probs)
    truth = _as_index(labels)
    confidence = matrix.max(axis=1)
    predicted = matrix.argmax(axis=1)
    correct = (predicted == truth).astype(float)
    order = np.argsort(-confidence, kind="stable")
    ordered = correct[order]
    count = len(ordered)
    coverage = np.arange(1, count + 1) / count
    selective = np.cumsum(ordered) / np.arange(1, count + 1)
    risk = 1.0 - selective
    aurc = float(_TRAPZ(risk, coverage)) if count > 1 else float(risk[0])
    return {
        "coverage": [float(value) for value in coverage],
        "selective_accuracy": [float(value) for value in selective],
        "risk": [float(value) for value in risk],
        "aurc": aurc,
    }


def coverage_at_accuracy(curve: dict, target: float = 0.95) -> float:
    """Smallest coverage whose selective accuracy reaches the target (1.0 if never)."""
    for coverage, accuracy in zip(curve["coverage"], curve["selective_accuracy"], strict=False):
        if accuracy >= target:
            return float(coverage)
    return 1.0


def accuracy_at_coverage(curve: dict, coverage_target: float) -> float:
    """Interpolate selective accuracy at a requested coverage."""
    coverage = np.asarray(curve["coverage"], dtype=float)
    accuracy = np.asarray(curve["selective_accuracy"], dtype=float)
    if coverage_target <= coverage[0]:
        return float(accuracy[0])
    if coverage_target >= coverage[-1]:
        return float(accuracy[-1])
    return float(np.interp(coverage_target, coverage, accuracy))


def fit_temperature(
    logits: Iterable[Sequence[float]],
    labels: Sequence[str | int],
    temperatures: Iterable[float] | None = None,
) -> dict:
    """Grid-search a temperature > 0 that minimises held-out NLL."""
    values = np.asarray(logits, dtype=float)
    truth = _as_index(labels)
    candidates = (
        np.asarray(list(temperatures), dtype=float)
        if temperatures is not None
        else np.linspace(0.5, 5.0, 91)
    )
    best_temperature = 1.0
    best_nll = float("inf")
    for temperature in candidates:
        if temperature <= 0:
            continue
        probs = softmax(values / temperature)
        nll = float(-np.mean(np.log(np.clip(probs[np.arange(len(truth)), truth], 1e-12, 1.0))))
        if nll < best_nll:
            best_temperature, best_nll = float(temperature), nll
    return {"temperature": best_temperature, "nll": best_nll}


def apply_temperature(
    logits: Iterable[Sequence[float]], temperature: float
) -> np.ndarray:
    return softmax(np.asarray(logits, dtype=float) / float(temperature))


def conformal_quantile(
    probs: Iterable[Sequence[float]], labels: Sequence[str | int], alpha: float = 0.10
) -> float:
    """LAC (least-ambiguous) conformal quantile with finite-sample correction."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    matrix = _validate_probs(probs)
    truth = _as_index(labels)
    scores = 1.0 - matrix[np.arange(len(truth)), truth]
    count = len(scores)
    rank = min(count, int(np.ceil((count + 1) * (1.0 - alpha))))
    return float(np.sort(scores)[rank - 1])


def conformal_set(probs: Iterable[Sequence[float]], qhat: float) -> list[list[str]]:
    """LAC prediction sets: include every class whose nonconformity is <= qhat."""
    matrix = _validate_probs(probs)
    sets: list[list[str]] = []
    for row in matrix:
        members = [
            CLASSES[index]
            for index in range(len(CLASSES))
            if (1.0 - float(row[index])) <= qhat + 1e-12
        ]
        if not members:
            members = [CLASSES[int(np.argmax(row))]]
        sets.append(sorted(members))
    return sets


def conformal_coverage(
    probs: Iterable[Sequence[float]], labels: Sequence[str | int], qhat: float
) -> float:
    sets = conformal_set(probs, qhat)
    truth = _as_index(labels)
    hits = sum(CLASSES[index] in members for index, members in zip(truth, sets, strict=False))
    return float(hits / len(sets))


def average_set_size(sets: Sequence[Sequence[str]]) -> float:
    return float(np.mean([len(members) for members in sets])) if sets else 0.0


def derive_verdict(
    probs: Sequence[float], qhat: float
) -> dict:
    """Turn a conformal set into a label + abstention reason.

    A singleton set is a confident verdict; a multi-class set is UNVERIFIED.
    The gate is therefore derived from a coverage target, not a fixed threshold.
    """
    row = _validate_probs([probs])[0]
    members = conformal_set([row], qhat)[0]
    confidence = float(row.max())
    if len(members) == 1:
        return {"label": members[0], "conformal_set": members, "abstain_reason": None, "confidence": confidence}
    reason = "low_evidence" if confidence < 0.5 else "ambiguous_claim"
    return {"label": "UNVERIFIED", "conformal_set": members, "abstain_reason": reason, "confidence": confidence}


def evaluate(
    probs: Iterable[Sequence[float]],
    labels: Sequence[str | int],
    alpha: float = 0.10,
    n_bins: int = 10,
) -> dict:
    """One-call evaluation bundle used by the CLI and the report."""
    matrix = _validate_probs(probs)
    truth = _as_index(labels)
    curve = risk_coverage_curve(matrix, truth)
    qhat = conformal_quantile(matrix, truth, alpha)
    sets = conformal_set(matrix, qhat)
    return {
        "n": int(len(truth)),
        "ece": expected_calibration_error(matrix, truth, n_bins)["ece"],
        "classwise_ece": classwise_ece(matrix, truth, n_bins),
        "brier": brier_score(matrix, truth),
        "aurc": curve["aurc"],
        "coverage_at_95_accuracy": coverage_at_accuracy(curve, 0.95),
        "accuracy_at_90_coverage": accuracy_at_coverage(curve, 0.90),
        "conformal_alpha": float(alpha),
        "conformal_qhat": qhat,
        "conformal_coverage": conformal_coverage(matrix, truth, qhat),
        "mean_set_size": average_set_size(sets),
        "singleton_rate": float(np.mean([len(members) == 1 for members in sets])),
        "abstain_rate": float(np.mean([len(members) > 1 for members in sets])),
    }


def fit_logistic_calibrator(
    features: Iterable[Sequence[float]], labels: Sequence[str | int]
):
    """Optional feature-based calibrator.

    Fits a multinomial logistic regression on detector features (for example
    final_score plus the four component scores) and returns an sklearn model
    with predict_proba in the canonical FAKE/REAL/UNVERIFIED column order.
    Imported lazily so the numpy-only evaluation path stays light.
    """
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(max_iter=1000)
    model.fit(np.asarray(features, dtype=float), _as_index(labels))
    return model
