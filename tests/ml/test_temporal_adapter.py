from __future__ import annotations

from datetime import datetime, timezone

import pytest

try:
    import torch  # noqa: F401
    import torch_geometric.data  # noqa: F401
    from ml.data.temporal_adapter import EDGE_FEATURES, NODE_FEATURES, build_temporal_data

    HAS_PYG = True
except Exception:  # pragma: no cover
    HAS_PYG = False


@pytest.mark.skipif(not HAS_PYG, reason="torch/torch_geometric not installed")
def test_build_temporal_data_shapes_and_flags() -> None:
    graph = {
        "nodes": [
            {
                "node_id": "user:u1",
                "type": "user",
                "user_id": "u1",
                "followers_count": 10,
                "friends_count": 5,
                "verified": True,
            },
            {
                "node_id": "tweet:t1",
                "type": "tweet",
                "tweet_id": "t1",
                "user_id": "u1",
                "kind": "source",
                "timestamp": datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc),
                "text": "hello",
            },
        ],
        "edges": [
            {
                "src": "user:u1",
                "dst": "tweet:t1",
                "edge_type": "authored",
                "delta_seconds": 0.0,
                "event_index": 0,
            }
        ],
    }

    data = build_temporal_data(graph)

    assert data.x.shape[1] == len(NODE_FEATURES)
    assert data.msg.shape[1] == len(EDGE_FEATURES)
