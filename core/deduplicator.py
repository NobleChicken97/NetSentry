"""
Embedding-based story deduplicator.
Groups NewsItems into clusters of near-duplicate stories so the detector
scores a cluster rather than individual items, reducing noise.

India note: Uses cosine similarity on 384-dim multilingual embeddings.
TF-IDF-based dedup is explicitly forbidden — it silently fails on Devanagari,
Tamil, Telugu, Bengali and other Indian scripts due to whitespace tokenisation.
Falls back to URL-identity dedup if the embedding model is unavailable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from nlp.multilingual_embedder import cosine_similarity, embed_texts
from sources.fetcher import NewsItem

logger = logging.getLogger(__name__)

SIMILARITY_THRESHOLD = 0.82   # cosine sim above this → same story cluster


@dataclass
class StoryCluster:
    cluster_id: str          # id of the item chosen as representative
    items: list[NewsItem] = field(default_factory=list)
    centroid: Optional[list[float]] = None

    @property
    def representative(self) -> NewsItem:
        """Return the highest-credibility item as the cluster representative."""
        return max(self.items, key=lambda i: i.source_credibility)


async def deduplicate(items: list[NewsItem]) -> list[StoryCluster]:
    """
    Cluster items by embedding similarity.
    Returns one StoryCluster per unique story.
    Falls back to identity clustering (one item per cluster) if embedding fails.
    """
    if not items:
        return []

    texts = [f"{it.title} {it.content[:200]}" for it in items]
    vectors = await embed_texts(texts)

    if vectors is None:
        logger.warning("Embeddings unavailable; falling back to URL-identity clustering")
        return _identity_clusters(items)

    clusters: list[StoryCluster] = []
    assigned: list[bool] = [False] * len(items)

    for i, (item, vec) in enumerate(zip(items, vectors, strict=False)):
        if assigned[i]:
            continue

        # Start a new cluster
        cluster = StoryCluster(cluster_id=item.id, items=[item], centroid=vec)
        assigned[i] = True

        for j in range(i + 1, len(items)):
            if assigned[j]:
                continue
            sim = cosine_similarity(vec, vectors[j])
            if sim >= SIMILARITY_THRESHOLD:
                cluster.items.append(items[j])
                assigned[j] = True

        clusters.append(cluster)

    logger.info("Deduplicated %d items into %d clusters", len(items), len(clusters))
    return clusters


def _identity_clusters(items: list[NewsItem]) -> list[StoryCluster]:
    """One cluster per item — fallback when embeddings are unavailable."""
    seen_urls: dict[str, StoryCluster] = {}
    clusters: list[StoryCluster] = []
    for item in items:
        if item.url in seen_urls:
            seen_urls[item.url].items.append(item)
        else:
            c = StoryCluster(cluster_id=item.id, items=[item])
            seen_urls[item.url] = c
            clusters.append(c)
    return clusters
