"""Temporal graph builder.

Converts thread dictionaries into a temporal graph representation used by
models and coordination analysis.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any


def build_temporal_graph(thread: dict) -> dict[str, Any]:
    """Build a temporal graph from a normalized thread dict.

    The initial Phase 0 graph keeps both users and tweets as nodes. It emits:
    - authored edges: user -> tweet
    - reply edges: parent tweet -> reply tweet
    - reply_user edges: parent user -> reply user
    - mention edges: author user -> mentioned user

    If a reply parent cannot be found in the loaded events, the source tweet is
    used as the parent so sparse PHEME layouts still produce a star cascade.
    """
    events = sorted(
        [event for event in thread.get("events", []) if event.get("timestamp") is not None],
        key=lambda event: event["timestamp"],
    )
    if not events:
        return _empty_graph(thread)

    source_event = thread.get("source") or events[0]
    source_tweet_id = _event_tweet_id(source_event, fallback="source")
    source_tweet_node_id = _node_id("tweet", source_tweet_id)
    source_user_node_id = _node_id("user", _event_user_id(source_event, fallback="source"))
    start_time = events[0]["timestamp"]

    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    tweet_to_user_node: dict[str, str] = {}
    tweet_depth: dict[str, int] = {}
    max_depth = 0

    for event_index, event in enumerate(events):
        timestamp = event["timestamp"]
        raw = event.get("raw") or {}
        tweet_id = _event_tweet_id(event, fallback=f"event-{event_index}")
        user_id = _event_user_id(event, fallback=f"unknown-{event_index}")
        tweet_node_id = _node_id("tweet", tweet_id)
        user_node_id = _node_id("user", user_id)

        _upsert_user_node(nodes, user_node_id, user_id, raw.get("user") or {})
        nodes[tweet_node_id] = {
            "node_id": tweet_node_id,
            "type": "tweet",
            "tweet_id": tweet_id,
            "user_id": user_id,
            "kind": event.get("kind"),
            "timestamp": timestamp,
            "text": event.get("text"),
        }

        _append_edge(
            edges,
            src=user_node_id,
            dst=tweet_node_id,
            edge_type="authored",
            timestamp=timestamp,
            start_time=start_time,
            event_index=event_index,
        )

        if event.get("kind") == "source":
            depth = 0
        else:
            parent_tweet_id = _parent_tweet_id(raw)
            parent_tweet_node_id = source_tweet_node_id
            parent_user_node_id = source_user_node_id
            depth = 1

            if parent_tweet_id in tweet_to_user_node:
                parent_tweet_node_id = _node_id("tweet", parent_tweet_id)
                parent_user_node_id = tweet_to_user_node[parent_tweet_id]
                depth = tweet_depth.get(parent_tweet_id, 0) + 1

            _append_edge(
                edges,
                src=parent_tweet_node_id,
                dst=tweet_node_id,
                edge_type="reply",
                timestamp=timestamp,
                start_time=start_time,
                event_index=event_index,
            )
            _append_edge(
                edges,
                src=parent_user_node_id,
                dst=user_node_id,
                edge_type="reply_user",
                timestamp=timestamp,
                start_time=start_time,
                event_index=event_index,
            )

        tweet_to_user_node[tweet_id] = user_node_id
        tweet_depth[tweet_id] = depth
        max_depth = max(max_depth, depth)

        for mentioned_user in _iter_mentions(raw):
            mentioned_user_id = _string_id(mentioned_user.get("id_str") or mentioned_user.get("id"))
            if mentioned_user_id is None:
                continue
            mentioned_node_id = _node_id("user", mentioned_user_id)
            _upsert_user_node(nodes, mentioned_node_id, mentioned_user_id, mentioned_user)
            _append_edge(
                edges,
                src=user_node_id,
                dst=mentioned_node_id,
                edge_type="mention",
                timestamp=timestamp,
                start_time=start_time,
                event_index=event_index,
            )

    return {
        "thread_id": thread.get("thread_id"),
        "event": thread.get("event"),
        "label": thread.get("label"),
        "veracity": thread.get("veracity"),
        "nodes": list(nodes.values()),
        "edges": edges,
        "cascade_size": len(events),
        "depth": max_depth,
        "span_seconds": _seconds_between(start_time, events[-1]["timestamp"]),
        "source_tweet_id": source_tweet_id,
    }


def _empty_graph(thread: dict) -> dict[str, Any]:
    return {
        "thread_id": thread.get("thread_id"),
        "event": thread.get("event"),
        "label": thread.get("label"),
        "veracity": thread.get("veracity"),
        "nodes": [],
        "edges": [],
        "cascade_size": 0,
        "depth": 0,
        "span_seconds": 0.0,
        "source_tweet_id": None,
    }


def _upsert_user_node(
    nodes: dict[str, dict[str, Any]],
    node_id: str,
    user_id: str,
    user: dict[str, Any],
) -> None:
    existing = nodes.get(node_id, {})
    nodes[node_id] = {
        "node_id": node_id,
        "type": "user",
        "user_id": user_id,
        "screen_name": user.get("screen_name") or existing.get("screen_name"),
        "followers_count": user.get("followers_count", existing.get("followers_count")),
        "friends_count": user.get("friends_count", existing.get("friends_count")),
        "verified": user.get("verified", existing.get("verified")),
    }


def _append_edge(
    edges: list[dict[str, Any]],
    *,
    src: str,
    dst: str,
    edge_type: str,
    timestamp: datetime,
    start_time: datetime,
    event_index: int,
) -> None:
    edges.append(
        {
            "src": src,
            "dst": dst,
            "edge_type": edge_type,
            "timestamp": timestamp,
            "delta_seconds": _seconds_between(start_time, timestamp),
            "event_index": event_index,
        }
    )


def _parent_tweet_id(raw_tweet: dict[str, Any]) -> str | None:
    return _string_id(
        raw_tweet.get("in_reply_to_status_id_str") or raw_tweet.get("in_reply_to_status_id")
    )


def _iter_mentions(raw_tweet: dict[str, Any]) -> list[dict[str, Any]]:
    entities = raw_tweet.get("entities") or {}
    mentions = entities.get("user_mentions") or []
    return [mention for mention in mentions if isinstance(mention, dict)]


def _event_tweet_id(event: dict[str, Any], *, fallback: str) -> str:
    return _string_id(event.get("tweet_id")) or fallback


def _event_user_id(event: dict[str, Any], *, fallback: str) -> str:
    return _string_id(event.get("user_id")) or fallback


def _node_id(node_type: str, value: str) -> str:
    return f"{node_type}:{value}"


def _string_id(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _seconds_between(start_time: datetime, end_time: datetime) -> float:
    return (end_time - start_time).total_seconds()
