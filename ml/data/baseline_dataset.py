"""Baseline dataset builder for early-window evaluation."""
from __future__ import annotations

from typing import Iterable

from ml.data.features import FEATURE_NAMES, extract_graph_features, vectorize_feature_dict
from ml.data.truncate import truncate_by_count, truncate_by_time
from ml.eval.targets import compute_time_to_peak_hours
from graph.builder import build_temporal_graph


def build_baseline_examples(
    threads: Iterable[dict],
    *,
    window_type: str,
    window_value: int,
    feature_names: Iterable[str] = FEATURE_NAMES,
) -> list[dict]:
    """Build baseline examples for a single early-window configuration."""
    examples: list[dict] = []
    for thread in threads:
        events = thread.get("events") or []
        truncated = _truncate_events(events, window_type=window_type, window_value=window_value)
        snapshot = dict(thread)
        snapshot["events"] = truncated

        graph = build_temporal_graph(snapshot)
        features = extract_graph_features(graph)
        feature_vector = vectorize_feature_dict(features, feature_names)

        examples.append(
            {
                "thread_id": thread.get("thread_id"),
                "event": thread.get("event"),
                "label": thread.get("label"),
                "window_type": window_type,
                "window_value": window_value,
                "features": features,
                "feature_vector": feature_vector,
                "virality_class": thread.get("virality_class"),
                "virality_label": thread.get("virality_label"),
                "time_to_peak_hours": compute_time_to_peak_hours(thread.get("events") or []),
            }
        )
    return examples


def _truncate_events(events: list[dict], *, window_type: str, window_value: int) -> list[dict]:
    if window_type == "time":
        return truncate_by_time(events, minutes=window_value)
    if window_type == "count":
        return truncate_by_count(events, count=window_value)
    raise ValueError(f"Unsupported window_type: {window_type}")
