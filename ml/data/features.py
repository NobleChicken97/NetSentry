"""Baseline feature extraction from temporal graphs."""
from __future__ import annotations

from statistics import median
from typing import Iterable

FEATURE_NAMES = [
    "node_count",
    "user_count",
    "tweet_count",
    "edge_authored",
    "edge_reply",
    "edge_reply_user",
    "edge_mention",
    "cascade_size",
    "depth",
    "span_seconds",
    "min_delta_seconds",
    "max_delta_seconds",
    "mean_delta_seconds",
    "p50_delta_seconds",
]


def extract_graph_features(graph: dict) -> dict[str, float]:
    """Extract numeric features from a temporal graph dict."""
    nodes = graph.get("nodes") or []
    edges = graph.get("edges") or []

    node_count = float(len(nodes))
    user_count = float(sum(1 for node in nodes if node.get("type") == "user"))
    tweet_count = float(sum(1 for node in nodes if node.get("type") == "tweet"))

    edge_authored = float(sum(1 for edge in edges if edge.get("edge_type") == "authored"))
    edge_reply = float(sum(1 for edge in edges if edge.get("edge_type") == "reply"))
    edge_reply_user = float(sum(1 for edge in edges if edge.get("edge_type") == "reply_user"))
    edge_mention = float(sum(1 for edge in edges if edge.get("edge_type") == "mention"))

    cascade_size = float(graph.get("cascade_size") or 0.0)
    depth = float(graph.get("depth") or 0.0)
    span_seconds = float(graph.get("span_seconds") or 0.0)

    deltas = [float(edge.get("delta_seconds")) for edge in edges if edge.get("delta_seconds") is not None]
    min_delta, max_delta, mean_delta, p50_delta = _delta_stats(deltas)

    return {
        "node_count": node_count,
        "user_count": user_count,
        "tweet_count": tweet_count,
        "edge_authored": edge_authored,
        "edge_reply": edge_reply,
        "edge_reply_user": edge_reply_user,
        "edge_mention": edge_mention,
        "cascade_size": cascade_size,
        "depth": depth,
        "span_seconds": span_seconds,
        "min_delta_seconds": min_delta,
        "max_delta_seconds": max_delta,
        "mean_delta_seconds": mean_delta,
        "p50_delta_seconds": p50_delta,
    }


def vectorize_feature_dict(
    features: dict[str, float],
    feature_names: Iterable[str] = FEATURE_NAMES,
) -> list[float]:
    """Convert a feature dict into a stable ordered vector."""
    return [float(features.get(name, 0.0)) for name in feature_names]


def _delta_stats(deltas: list[float]) -> tuple[float, float, float, float]:
    if not deltas:
        return 0.0, 0.0, 0.0, 0.0
    min_delta = min(deltas)
    max_delta = max(deltas)
    mean_delta = sum(deltas) / len(deltas)
    p50_delta = float(median(deltas))
    return min_delta, max_delta, mean_delta, p50_delta
