from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from core.deduplicator import StoryCluster
from graph.adapters import graph_dict_to_records, records_to_graph_dict
from ml.adapters import cluster_to_temporal_graph
from ml.temporal.inference import TemporalInference
from tests.conftest import make_item


def _cluster_with_spread(spread_count: int = 3) -> StoryCluster:
    item = make_item(title="Signal test story", source_key="twitter")
    now = datetime.now(timezone.utc)
    item.spread_count = spread_count
    item.spread_timestamps = [now + timedelta(minutes=i) for i in range(spread_count)]
    return StoryCluster(cluster_id=item.id, items=[item])


def test_cluster_to_temporal_graph_has_nodes_and_edges() -> None:
    graph = cluster_to_temporal_graph(_cluster_with_spread(2))
    assert len(graph["nodes"]) >= 2
    assert len(graph["edges"]) >= 2


def test_cluster_to_temporal_graph_cascade_size_positive() -> None:
    graph = cluster_to_temporal_graph(_cluster_with_spread(4))
    assert graph["cascade_size"] >= 1


@pytest.mark.asyncio
async def test_temporal_inference_returns_bounded_scores() -> None:
    inference = TemporalInference()
    signals = await inference.score_cluster(_cluster_with_spread(5))
    assert 0.0 <= signals.temporal_score <= 1.0
    assert 0.0 <= signals.tgnn_score <= 1.0
    assert 0.0 <= signals.virality_score <= 1.0


@pytest.mark.asyncio
async def test_temporal_inference_zero_spread_is_valid() -> None:
    inference = TemporalInference()
    signals = await inference.score_cluster(_cluster_with_spread(0))
    assert 0.0 <= signals.temporal_score <= 1.0


@pytest.mark.asyncio
async def test_temporal_inference_is_deterministic_heuristic() -> None:
    """B-1b honesty contract: the live temporal score is a deterministic
    heuristic (not the trained TGN), so the same cluster always yields the
    same score and temporal_score is a stable alias of tgnn_score."""
    inference = TemporalInference()
    cluster = _cluster_with_spread(5)
    first = await inference.score_cluster(cluster)
    second = await inference.score_cluster(cluster)
    assert first.tgnn_score == second.tgnn_score == first.temporal_score
    assert first.virality_score == second.virality_score


def test_graph_adapter_to_records_split_types() -> None:
    ts = datetime.now(timezone.utc)
    graph = {
        "nodes": [
            {"node_id": "user:u1", "type": "user"},
            {"node_id": "tweet:t1", "type": "tweet"},
        ],
        "edges": [{"src": "user:u1", "dst": "tweet:t1", "edge_type": "authored", "timestamp": ts}],
    }
    users, news, shares = graph_dict_to_records(graph)
    assert len(users) == 1
    assert len(news) == 1
    assert len(shares) == 1


def test_graph_adapter_roundtrip_edge_shape() -> None:
    ts = datetime.now(timezone.utc)
    users = [{"node_id": "user:u1", "type": "user"}]
    news = [{"node_id": "tweet:t1", "type": "tweet"}]
    shares = [{"src_user_id": "user:u1", "dst_news_id": "tweet:t1", "edge_type": "authored", "timestamp": ts, "delta_seconds": 0.0, "event_index": 0}]
    rebuilt = records_to_graph_dict(users, news, shares)
    assert rebuilt["edges"][0]["src"] == "user:u1"
    assert rebuilt["edges"][0]["dst"] == "tweet:t1"


def test_graph_adapter_roundtrip_counts() -> None:
    ts = datetime.now(timezone.utc)
    users = [{"node_id": "user:u1", "type": "user"}, {"node_id": "user:u2", "type": "user"}]
    news = [{"node_id": "tweet:t1", "type": "tweet"}]
    shares = [
        {"src_user_id": "user:u1", "dst_news_id": "tweet:t1", "edge_type": "authored", "timestamp": ts, "delta_seconds": 0.0, "event_index": 0},
        {"src_user_id": "user:u2", "dst_news_id": "tweet:t1", "edge_type": "reply_user", "timestamp": ts, "delta_seconds": 1.0, "event_index": 1},
    ]
    rebuilt = records_to_graph_dict(users, news, shares)
    assert len(rebuilt["nodes"]) == 3
    assert len(rebuilt["edges"]) == 2


def test_temporal_graph_contains_source_tweet_id() -> None:
    graph = cluster_to_temporal_graph(_cluster_with_spread(1))
    assert "source_tweet_id" in graph


def test_temporal_graph_span_seconds_non_negative() -> None:
    graph = cluster_to_temporal_graph(_cluster_with_spread(3))
    assert graph.get("span_seconds", 0.0) >= 0.0
