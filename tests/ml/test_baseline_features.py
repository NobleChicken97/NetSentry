from __future__ import annotations

from datetime import datetime, timedelta, timezone

from ml.data.features import FEATURE_NAMES, extract_graph_features, vectorize_feature_dict
from ml.eval.targets import compute_time_to_peak_hours


def test_extract_graph_features_counts_nodes_edges_and_deltas() -> None:
    graph = {
        "nodes": [
            {"node_id": "user:u1", "type": "user"},
            {"node_id": "user:u2", "type": "user"},
            {"node_id": "tweet:t1", "type": "tweet"},
            {"node_id": "tweet:t2", "type": "tweet"},
        ],
        "edges": [
            {"edge_type": "authored", "delta_seconds": 0.0},
            {"edge_type": "reply", "delta_seconds": 30.0},
            {"edge_type": "reply_user", "delta_seconds": 30.0},
            {"edge_type": "mention", "delta_seconds": 60.0},
        ],
        "cascade_size": 4,
        "depth": 2,
        "span_seconds": 120.0,
    }

    features = extract_graph_features(graph)

    assert features["node_count"] == 4.0
    assert features["user_count"] == 2.0
    assert features["tweet_count"] == 2.0
    assert features["edge_authored"] == 1.0
    assert features["edge_reply"] == 1.0
    assert features["edge_reply_user"] == 1.0
    assert features["edge_mention"] == 1.0
    assert features["cascade_size"] == 4.0
    assert features["depth"] == 2.0
    assert features["span_seconds"] == 120.0
    assert features["min_delta_seconds"] == 0.0
    assert features["max_delta_seconds"] == 60.0
    assert features["mean_delta_seconds"] == 30.0

    vector = vectorize_feature_dict(features, FEATURE_NAMES)
    assert len(vector) == len(FEATURE_NAMES)


def test_time_to_peak_hours_uses_peak_activity_bin() -> None:
    start = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    events = [
        {"timestamp": start + timedelta(minutes=5)},
        {"timestamp": start + timedelta(minutes=10)},
        {"timestamp": start + timedelta(hours=1, minutes=5)},
        {"timestamp": start + timedelta(hours=1, minutes=10)},
        {"timestamp": start + timedelta(hours=1, minutes=20)},
    ]

    time_to_peak = compute_time_to_peak_hours(events)
    assert time_to_peak == 1.0
