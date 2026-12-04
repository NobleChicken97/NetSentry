"""Adapters for coordination detection inputs."""
from __future__ import annotations

from datetime import datetime, timezone

from sources.fetcher import NewsItem


def items_to_events(items: list[NewsItem]) -> list[dict]:
    """Convert NewsItems into trace-friendly event dictionaries."""
    events: list[dict] = []
    for item in items:
        author_id = f"source:{item.source_key}"
        events.append(
            {
                "tweet_id": f"news:{item.id}",
                "user_id": author_id,
                "timestamp": _as_utc(item.published_at),
                "raw": {
                    "entities": {
                        "hashtags": [],
                        "urls": [{"expanded_url": item.url}],
                        "user_mentions": [],
                    }
                },
            }
        )

        for idx, spread_ts in enumerate(item.spread_timestamps):
            spread_user = f"amplifier:{item.id}:{idx}"
            events.append(
                {
                    "tweet_id": f"share:{item.id}:{idx}",
                    "user_id": spread_user,
                    "timestamp": _as_utc(spread_ts),
                    "raw": {
                        "retweeted_status": {"id_str": f"news:{item.id}"},
                        "entities": {
                            "hashtags": [],
                            "urls": [{"expanded_url": item.url}],
                            "user_mentions": [{"id_str": author_id}],
                        },
                    },
                }
            )
    return events


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)
