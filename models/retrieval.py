"""Ranking and retrieval metrics for the claim-retrieval probe.

The probe compares encoders on the same query/candidate set. This module is
numpy-only so the metric logic is testable without loading a model.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def rank_candidates(similarity: Iterable[Sequence[float]]) -> np.ndarray:
    """Return candidate indices sorted by descending similarity, per query."""
    matrix = np.asarray(similarity, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("similarity must be a 2-D query x candidate matrix")
    return np.argsort(-matrix, axis=1, kind="stable")


def recall_at_k(
    ranked: np.ndarray, gold_indices: Sequence[int], k: int
) -> float:
    """Share of queries whose gold candidate appears in the top k."""
    if len(gold_indices) != len(ranked):
        raise ValueError("gold_indices and ranked must have the same length")
    if k <= 0:
        raise ValueError("k must be positive")
    hits = [
        int(gold) in {int(candidate) for candidate in ranked[index, :k]}
        for index, gold in enumerate(gold_indices)
    ]
    return float(np.mean(hits)) if hits else 0.0


def mean_reciprocal_rank(ranked: np.ndarray, gold_indices: Sequence[int]) -> float:
    """Mean of 1 / (rank of the gold candidate), 0 when it is absent."""
    if len(gold_indices) != len(ranked):
        raise ValueError("gold_indices and ranked must have the same length")
    reciprocals: list[float] = []
    for index, gold in enumerate(gold_indices):
        positions = np.flatnonzero(ranked[index] == int(gold))
        reciprocals.append(1.0 / (int(positions[0]) + 1) if positions.size else 0.0)
    return float(np.mean(reciprocals)) if reciprocals else 0.0


def retrieval_metrics(
    similarity: Iterable[Sequence[float]],
    gold_indices: Sequence[int],
    ks: Sequence[int] = (1, 5, 10),
) -> dict:
    """Recall@k and MRR for a query x candidate similarity matrix."""
    ranked = rank_candidates(similarity)
    return {
        "n": int(len(gold_indices)),
        "n_candidates": int(np.asarray(similarity).shape[1]),
        **{f"recall@{k}": recall_at_k(ranked, gold_indices, k) for k in ks},
        "mrr": mean_reciprocal_rank(ranked, gold_indices),
    }
