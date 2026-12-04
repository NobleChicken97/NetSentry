"""Adapter to convert temporal graphs into PyG TemporalData."""
from __future__ import annotations

from typing import Any

NODE_FEATURES = [
    "is_user",
    "is_tweet",
    "followers_count",
    "friends_count",
    "verified",
    "text_length",
    "is_source",
    "is_reaction",
]

EDGE_FEATURES = [
    "edge_authored",
    "edge_reply",
    "edge_reply_user",
    "edge_mention",
    "delta_seconds",
    "event_index",
]

EDGE_TYPE_INDEX = {
    "authored": 0,
    "reply": 1,
    "reply_user": 2,
    "mention": 3,
}


def build_temporal_data(graph: dict) -> "TemporalData":  # noqa: F821 - imported via _require_pyg()
    """Convert a temporal graph dict into a PyG TemporalData object."""
    torch, TemporalData = _require_pyg()

    nodes = graph.get("nodes") or []
    edges = graph.get("edges") or []

    node_ids = [node.get("node_id") for node in nodes]
    node_index = {node_id: idx for idx, node_id in enumerate(node_ids) if node_id is not None}

    x = torch.zeros((len(nodes), len(NODE_FEATURES)), dtype=torch.float32)
    for idx, node in enumerate(nodes):
        _fill_node_features(x, idx, node)

    edges_sorted = sorted(edges, key=lambda edge: float(edge.get("delta_seconds") or 0.0))
    src, dst, t, msg = _build_edge_tensors(edges_sorted, node_index, torch)

    data = TemporalData(src=src, dst=dst, t=t, msg=msg)
    data.x = x
    data.node_ids = node_ids
    return data


def _fill_node_features(x: Any, index: int, node: dict) -> None:
    is_user = 1.0 if node.get("type") == "user" else 0.0
    is_tweet = 1.0 if node.get("type") == "tweet" else 0.0
    followers = float(node.get("followers_count") or 0.0)
    friends = float(node.get("friends_count") or 0.0)
    verified = 1.0 if node.get("verified") else 0.0
    text_length = float(len(node.get("text") or "")) if is_tweet else 0.0
    is_source = 1.0 if node.get("kind") == "source" else 0.0
    is_reaction = 1.0 if node.get("kind") == "reaction" else 0.0

    x[index] = x.new_tensor(
        [
            is_user,
            is_tweet,
            followers,
            friends,
            verified,
            text_length,
            is_source,
            is_reaction,
        ]
    )


def _build_edge_tensors(edges: list[dict], node_index: dict[str, int], torch: Any) -> tuple[Any, Any, Any, Any]:
    if not edges:
        empty_long = torch.zeros((0,), dtype=torch.long)
        empty_float = torch.zeros((0,), dtype=torch.float32)
        empty_msg = torch.zeros((0, len(EDGE_FEATURES)), dtype=torch.float32)
        return empty_long, empty_long, empty_float, empty_msg

    src_list: list[int] = []
    dst_list: list[int] = []
    t_list: list[float] = []
    msg_list: list[list[float]] = []

    for edge in edges:
        src_id = node_index.get(edge.get("src"))
        dst_id = node_index.get(edge.get("dst"))
        if src_id is None or dst_id is None:
            continue

        edge_type = edge.get("edge_type")
        one_hot = [0.0 for _ in range(4)]
        if edge_type in EDGE_TYPE_INDEX:
            one_hot[EDGE_TYPE_INDEX[edge_type]] = 1.0

        delta = float(edge.get("delta_seconds") or 0.0)
        event_index = float(edge.get("event_index") or 0.0)

        src_list.append(src_id)
        dst_list.append(dst_id)
        t_list.append(delta)
        msg_list.append(one_hot + [delta, event_index])

    src = torch.tensor(src_list, dtype=torch.long)
    dst = torch.tensor(dst_list, dtype=torch.long)
    t = torch.tensor(t_list, dtype=torch.float32)
    msg = torch.tensor(msg_list, dtype=torch.float32)

    return src, dst, t, msg


def _require_pyg() -> tuple[Any, Any]:
    try:
        import torch
        from torch_geometric.data import TemporalData
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("torch and torch_geometric are required for TemporalData") from exc
    return torch, TemporalData
