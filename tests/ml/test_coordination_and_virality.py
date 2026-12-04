from __future__ import annotations

import pytest

from actors.cluster import build_similarity_edges, detect_coordination, vectorize_trace
from ml.eval.virality import assign_virality_bins, compute_virality_thresholds


def test_vectorize_trace_prefixes_behavior_features() -> None:
    trace = {
        "hashtags": {"news": 2},
        "domains": {"example.com": 1},
        "urls": {"https://example.com/a": 1},
        "mentioned_users": {"u2": 1},
        "retweeted_tweet_ids": {"rt1": 1},
        "active_hours": {"2026-01-01T10": 3},
    }

    vector = vectorize_trace(trace)

    assert vector["hashtag:news"] == 2.0
    assert vector["domain:example.com"] == 1.0
    assert vector["url:https://example.com/a"] == 1.0
    assert vector["mention:u2"] == 1.0
    assert vector["retweet:rt1"] == 1.0
    assert vector["hour:2026-01-01T10"] == 3.0


def test_build_similarity_edges_uses_cosine_and_threshold() -> None:
    traces = {
        "u1": {"hashtags": {"news": 1}, "domains": {"example.com": 1}},
        "u2": {"hashtags": {"news": 1}, "domains": {"example.com": 1}},
        "u3": {"hashtags": {"sports": 1}, "domains": {"other.com": 1}},
    }

    edges = build_similarity_edges(traces, min_similarity=0.5)

    assert len(edges) == 1
    assert edges[0]["src_user_id"] == "u1"
    assert edges[0]["dst_user_id"] == "u2"
    assert edges[0]["similarity"] == pytest.approx(1.0)


def test_detect_coordination_returns_connected_clusters() -> None:
    traces = {
        "u1": {"hashtags": {"news": 1}, "domains": {"example.com": 1}},
        "u2": {"hashtags": {"news": 1}, "domains": {"example.com": 1}},
        "u3": {"hashtags": {"sports": 1}, "domains": {"other.com": 1}},
    }

    clusters = detect_coordination(traces, min_similarity=0.5)
    assert len(clusters) == 1
    assert clusters[0]["members"] == ["u1", "u2"]


def test_detect_coordination_supports_weighted_louvain() -> None:
    traces = {
        "u1": {"hashtags": {"a": 1}, "domains": {"one": 1}},
        "u2": {
            "hashtags": {"a": 1},
            "domains": {"one": 1},
            "active_hours": {"bridge": 1},
        },
        "u3": {
            "hashtags": {"b": 1},
            "domains": {"two": 1},
            "active_hours": {"bridge": 1},
        },
        "u4": {"hashtags": {"b": 1}, "domains": {"two": 1}},
    }

    clusters = detect_coordination(
        traces,
        min_similarity=0.1,
        method="louvain",
    )

    assert [cluster["members"] for cluster in clusters] == [
        ["u1", "u2"],
        ["u3", "u4"],
    ]


def test_detect_coordination_rejects_unknown_method() -> None:
    with pytest.raises(ValueError, match="method"):
        detect_coordination({}, method="unknown")


def test_compute_thresholds_are_per_event() -> None:
    threads = [
        {"thread_id": "a-low", "event": "a", "stats": {"reaction_count": 1}},
        {"thread_id": "a-mid", "event": "a", "stats": {"reaction_count": 5}},
        {"thread_id": "a-high", "event": "a", "stats": {"reaction_count": 20}},
        {"thread_id": "b-low", "event": "b", "stats": {"reaction_count": 10}},
        {"thread_id": "b-mid", "event": "b", "stats": {"reaction_count": 50}},
        {"thread_id": "b-high", "event": "b", "stats": {"reaction_count": 100}},
    ]

    thresholds = compute_virality_thresholds(threads)
    assert thresholds["a"] == {"low_max": 1.0, "medium_max": 5.0}
    assert thresholds["b"] == {"low_max": 10.0, "medium_max": 50.0}


def test_assign_virality_bins_adds_labels_without_mutating_input() -> None:
    threads = [
        {"thread_id": "a-low", "event": "a", "stats": {"reaction_count": 1}},
        {"thread_id": "a-mid", "event": "a", "stats": {"reaction_count": 5}},
        {"thread_id": "a-high", "event": "a", "stats": {"reaction_count": 20}},
    ]

    labeled = assign_virality_bins(threads)
    assert [thread["virality_label"] for thread in labeled] == ["low", "medium", "high"]
    assert "virality_label" not in threads[0]
