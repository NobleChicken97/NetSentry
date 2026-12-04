"""Graph schema adapters for round-tripping temporal graph dictionaries."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def graph_dict_to_records(graph: dict[str, Any]) -> tuple[list[dict], list[dict], list[dict]]:
    """Split a temporal graph dict into user/news/share record lists."""
    nodes = graph.get("nodes") or []
    edges = graph.get("edges") or []

    users = [node for node in nodes if node.get("type") == "user"]
    news = [node for node in nodes if node.get("type") == "tweet"]

    shares: list[dict] = []
    for edge in edges:
        shares.append(
            {
                "src_user_id": edge.get("src"),
                "dst_news_id": edge.get("dst"),
                "timestamp": _ensure_datetime(edge.get("timestamp")),
                "edge_type": edge.get("edge_type"),
                "delta_seconds": float(edge.get("delta_seconds") or 0.0),
                "event_index": int(edge.get("event_index") or 0),
            }
        )
    return users, news, shares


def records_to_graph_dict(users: list[dict], news: list[dict], shares: list[dict]) -> dict[str, Any]:
    """Rebuild a temporal graph dict from user/news/share records."""
    nodes = list(users) + list(news)
    edges: list[dict] = []
    for share in shares:
        edges.append(
            {
                "src": share.get("src_user_id"),
                "dst": share.get("dst_news_id"),
                "edge_type": share.get("edge_type") or "unknown",
                "timestamp": _ensure_datetime(share.get("timestamp")),
                "delta_seconds": float(share.get("delta_seconds") or 0.0),
                "event_index": int(share.get("event_index") or 0),
            }
        )

    return {
        "nodes": nodes,
        "edges": edges,
        "cascade_size": len(news),
        "depth": 0,
        "span_seconds": max([edge["delta_seconds"] for edge in edges], default=0.0),
    }


def _ensure_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)
        except ValueError:
            pass
    return datetime.now(timezone.utc)
