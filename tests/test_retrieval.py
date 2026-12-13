"""Tests for the retrieval metric helpers."""

from __future__ import annotations

import numpy as np

from models.retrieval import (
    mean_reciprocal_rank,
    rank_candidates,
    recall_at_k,
    retrieval_metrics,
)


def test_rank_candidates_and_perfect_retrieval():
    similarity = np.array([[0.9, 0.1, 0.0], [0.0, 0.8, 0.2]])
    ranked = rank_candidates(similarity)
    assert ranked.tolist() == [[0, 1, 2], [1, 2, 0]]
    metrics = retrieval_metrics(similarity, [0, 1], ks=(1, 2))
    assert metrics["recall@1"] == 1.0
    assert metrics["mrr"] == 1.0


def test_second_rank_hits_at_five_not_one():
    similarity = np.array([[0.9, 0.8, 0.1]])
    ranked = rank_candidates(similarity)
    assert recall_at_k(ranked, [1], 1) == 0.0
    assert recall_at_k(ranked, [1], 5) == 1.0
    assert mean_reciprocal_rank(ranked, [1]) == 0.5


def test_missing_gold_scores_zero():
    similarity = np.array([[0.9, 0.8]])
    metrics = retrieval_metrics(similarity, [99], ks=(1, 2))
    assert metrics["recall@1"] == 0.0
    assert metrics["mrr"] == 0.0
