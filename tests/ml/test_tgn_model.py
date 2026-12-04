from __future__ import annotations

from datetime import datetime, timezone

import pytest

try:
    import torch_geometric.data  # noqa: F401
    from ml.data.temporal_adapter import build_temporal_data
    from ml.temporal.heads import MultiTaskHead
    from ml.temporal.tgn import TGNEncoder

    HAS_TORCH = True
except Exception:  # pragma: no cover
    HAS_TORCH = False


@pytest.mark.skipif(not HAS_TORCH, reason="torch/torch_geometric not installed")
def test_tgn_forward_and_heads_shapes() -> None:
    graph = {
        "nodes": [
            {"node_id": "user:u1", "type": "user", "followers_count": 10, "friends_count": 5, "verified": True},
            {"node_id": "tweet:t1", "type": "tweet", "kind": "source", "timestamp": datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc), "text": "hello"},
            {"node_id": "tweet:t2", "type": "tweet", "kind": "reaction", "timestamp": datetime(2026, 1, 1, 0, 1, tzinfo=timezone.utc), "text": "reply"},
        ],
        "edges": [
            {"src": "user:u1", "dst": "tweet:t1", "edge_type": "authored", "delta_seconds": 0.0, "event_index": 0},
            {"src": "tweet:t1", "dst": "tweet:t2", "edge_type": "reply", "delta_seconds": 60.0, "event_index": 1},
        ],
    }

    data = build_temporal_data(graph)
    encoder = TGNEncoder(node_feature_dim=data.x.shape[1], edge_feature_dim=data.msg.shape[1], hidden_dim=16)
    embedding = encoder(data)
    assert embedding.shape == (16,)

    head = MultiTaskHead(input_dim=16, num_classes=3)
    logits, reg = head(embedding.unsqueeze(0))
    assert logits.shape == (1, 3)
    assert reg.shape == (1, 1)

    embedding.sum().backward()
    assert any(parameter.grad is not None for parameter in encoder.parameters())
