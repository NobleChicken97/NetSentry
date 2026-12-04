"""Virality binning utilities."""
from __future__ import annotations

from copy import deepcopy
from math import ceil
from typing import Iterable

VIRALITY_LABELS = ("low", "medium", "high")


def compute_virality_thresholds(
    threads: Iterable[dict],
    *,
    quantiles: tuple[float, float] = (0.33, 0.66),
) -> dict[str, dict[str, float]]:
    """Compute per-event low/medium thresholds from reaction counts."""
    threads_by_event: dict[str, list[float]] = {}
    for thread in threads:
        event = thread.get("event")
        if not event:
            raise ValueError("Thread is missing event for virality binning")
        threads_by_event.setdefault(str(event), []).append(_virality_score(thread))

    thresholds: dict[str, dict[str, float]] = {}
    for event, scores in sorted(threads_by_event.items()):
        sorted_scores = sorted(scores)
        thresholds[event] = {
            "low_max": _nearest_rank_value(sorted_scores, quantiles[0]),
            "medium_max": _nearest_rank_value(sorted_scores, quantiles[1]),
        }
    return thresholds


def assign_virality_bins(
    threads: Iterable[dict],
    *,
    quantiles: tuple[float, float] = (0.33, 0.66),
) -> list[dict]:
    """Return thread copies with per-event virality labels and classes."""
    threads_list = list(threads)
    thresholds = compute_virality_thresholds(threads_list, quantiles=quantiles)
    labeled: list[dict] = []

    for thread in threads_list:
        thread_copy = deepcopy(thread)
        event = str(thread_copy["event"])
        score = _virality_score(thread_copy)
        label, class_index = _label_for_score(score, thresholds[event])
        thread_copy["virality_score"] = score
        thread_copy["virality_label"] = label
        thread_copy["virality_class"] = class_index
        thread_copy["virality_thresholds"] = dict(thresholds[event])
        labeled.append(thread_copy)
    return labeled


def _virality_score(thread: dict) -> float:
    stats = thread.get("stats") or {}
    if "reaction_count" in stats:
        return float(stats["reaction_count"])
    reactions = thread.get("reactions")
    if isinstance(reactions, list):
        return float(len(reactions))
    events = thread.get("events")
    if isinstance(events, list):
        return float(max(0, len(events) - 1))
    raise ValueError("Thread has no reaction_count, reactions, or events for virality binning")


def _nearest_rank_value(sorted_scores: list[float], quantile: float) -> float:
    if not sorted_scores:
        raise ValueError("Cannot compute virality thresholds for an empty event group")
    rank = max(1, ceil(len(sorted_scores) * quantile))
    return sorted_scores[min(rank - 1, len(sorted_scores) - 1)]


def _label_for_score(score: float, threshold: dict[str, float]) -> tuple[str, int]:
    if score <= threshold["low_max"]:
        return VIRALITY_LABELS[0], 0
    if score <= threshold["medium_max"]:
        return VIRALITY_LABELS[1], 1
    return VIRALITY_LABELS[2], 2
