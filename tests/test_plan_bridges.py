from __future__ import annotations

from datetime import datetime, timezone

import pytest

from actors.detector import detect_actors
from core.deduplicator import StoryCluster
from graph.adapters import graph_dict_to_records, records_to_graph_dict
from models.detector import FakeNewsDetector
from tests.conftest import make_item


def test_graph_adapter_roundtrip() -> None:
    ts = datetime(2026, 1, 1, tzinfo=timezone.utc)
    graph = {
        "nodes": [
            {"node_id": "user:u1", "type": "user", "user_id": "u1"},
            {"node_id": "tweet:t1", "type": "tweet", "tweet_id": "t1", "timestamp": ts},
        ],
        "edges": [
            {
                "src": "user:u1",
                "dst": "tweet:t1",
                "edge_type": "authored",
                "timestamp": ts,
                "delta_seconds": 0.0,
                "event_index": 0,
            }
        ],
    }

    users, news, shares = graph_dict_to_records(graph)
    rebuilt = records_to_graph_dict(users, news, shares)

    assert len(rebuilt["nodes"]) == len(graph["nodes"])
    assert len(rebuilt["edges"]) == len(graph["edges"])
    assert rebuilt["edges"][0]["edge_type"] == "authored"


@pytest.mark.asyncio
async def test_coordination_wiring() -> None:
    item = make_item(title="Shared hoax")
    now = datetime.now(timezone.utc)
    item.spread_timestamps = [now, now]

    detector = FakeNewsDetector()
    result = await detector.detect(StoryCluster(cluster_id=item.id, items=[item]))

    assert result.cib_detected is True
    assert result.actor_cluster_id is not None


@pytest.mark.asyncio
async def test_detect_actors_returns_cluster_list() -> None:
    item = make_item(title="Another coordinated spread")
    now = datetime.now(timezone.utc)
    item.spread_timestamps = [now, now]

    clusters = await detect_actors([item])
    assert isinstance(clusters, list)
    assert len(clusters) >= 1
