"""Async coordination detection wrapper for detector pipeline wiring."""
from __future__ import annotations

from actors.adapters import items_to_events
from actors.cluster import detect_coordination
from sources.fetcher import NewsItem


async def detect_actors(
    items: list[NewsItem], *, min_similarity: float = 0.5, top_frac: float = 0.5
) -> list[dict]:
    """Detect coordinated actor clusters from cluster items."""
    events = items_to_events(items)
    return detect_coordination(
        events,
        min_similarity=min_similarity,
        top_frac=top_frac,
        min_cluster_size=2,
    )
