"""Adapters bridging app-level items to ML temporal graph inputs."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from core.deduplicator import StoryCluster
from graph.builder import build_temporal_graph


def cluster_to_temporal_graph(cluster: StoryCluster) -> dict[str, Any]:
    """Convert a StoryCluster into the temporal graph thread format."""
    if not cluster.items:
        return {"nodes": [], "edges": [], "cascade_size": 0, "depth": 0, "span_seconds": 0.0}

    items = sorted(cluster.items, key=lambda it: it.published_at)
    source_item = items[0]

    events: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        base_ts = _as_utc(item.published_at)
        source_user_id = f"source:{item.source_key}"
        source_tweet_id = f"news:{item.id}"

        events.append(
            {
                "tweet_id": source_tweet_id,
                "user_id": source_user_id,
                "timestamp": base_ts,
                "text": item.title,
                "kind": "source" if idx == 0 else "reaction",
                "raw": {
                    "user": {
                        "id_str": source_user_id,
                        "screen_name": item.source_name,
                        "followers_count": int(max(1.0, item.source_credibility * 10000)),
                        "friends_count": 100,
                        "verified": item.source_tier <= 1,
                    },
                    "entities": {"user_mentions": [], "hashtags": [], "urls": [{"expanded_url": item.url}]},
                },
            }
        )

        for spread_idx, spread_ts in enumerate(item.spread_timestamps):
            spread_time = _as_utc(spread_ts)
            user_id = f"spread:{item.id}:{spread_idx}"
            events.append(
                {
                    "tweet_id": f"share:{item.id}:{spread_idx}",
                    "user_id": user_id,
                    "timestamp": spread_time,
                    "text": item.title,
                    "kind": "reaction",
                    "raw": {
                        "in_reply_to_status_id_str": source_tweet_id,
                        "user": {
                            "id_str": user_id,
                            "screen_name": "spread_user",
                            "followers_count": 50,
                            "friends_count": 25,
                            "verified": False,
                        },
                        "entities": {"user_mentions": [{"id_str": source_user_id}], "hashtags": [], "urls": []},
                    },
                }
            )

    thread = {
        "thread_id": cluster.cluster_id,
        "event": "live",
        "label": source_item.label,
        "veracity": source_item.label,
        "source": events[0],
        "events": sorted(events, key=lambda ev: ev["timestamp"]),
    }
    return build_temporal_graph(thread)


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)
