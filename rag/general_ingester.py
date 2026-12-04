"""
General news ingester for the mainstream/regional corpus (Tier 1, 1.5, 2 sources
from config/sources.py — The Hindu, PTI, Indian Express, NDTV, ANI, PIB Fact Check,
Hindustan Times, Times of India, India Today, Dainik Bhaskar, Aaj Tak, and regional
papers). Runs on a schedule, same shape as rag/ingester.py.

Deliberately writes to a SEPARATE Qdrant collection (indian_general_news), not
indian_fakenews_kb. rag/knowledge_base.py's search() has no tier filter and feeds
straight into RAGScorer's FAKE/REAL verdict logic — a mainstream news article has
no genuine verdict, so mixing it into that collection would corrupt the primary
scoring signal (e.g. a real, corroborated headline could get tagged UNVERIFIED at
high confidence via band-1 similarity). This collection is for a later "story
presence in mainstream coverage" / cross-source-disagreement signal, not yet wired
into models/detector.py — that's a separate decision against the frozen score
formula.

Coverage note: of the 17 Tier 1/1.5/2 sources in config/sources.py, 9 have live
RSS feeds as of 2026-08-18 (the_hindu, indian_express, ndtv, pib_factcheck,
hindustan_times, times_of_india, india_today, aaj_tak, sakshi); the other 8 are
dead (HTML-only pages, 403/404/500, or non-resolving domains) with no working
alternate found — see inline notes in config/sources.py. Dead feeds are skipped
gracefully (logged, not fatal) same as rag/ingester.py.
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

import aiohttp
import feedparser
from sentence_transformers import SentenceTransformer
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.models import (
    Distance,
    PointStruct,
    VectorParams,
    UpdateStatus,
)

from config.sources import TIER1_SOURCES, TIER1_5_SOURCES, TIER2_SOURCES, SourceConfig
from rag.ingester import extract_topic_tags, _item_id

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COLLECTION_NAME = "indian_general_news"
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
VECTOR_SIZE = 384

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")

GENERAL_NEWS_SOURCES: list[SourceConfig] = [
    s for s in (TIER1_SOURCES + TIER1_5_SOURCES + TIER2_SOURCES) if s.rss_url
]


# ---------------------------------------------------------------------------
# Data model for a single ingested item
# ---------------------------------------------------------------------------

@dataclass
class NewsItem:
    id: str
    title: str
    content: str
    url: str
    source_key: str
    source_name: str
    language: str
    credibility: float
    tier: int
    date: str               # ISO 8601
    topic_tags: list[str] = field(default_factory=list)
    ingested_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


# ---------------------------------------------------------------------------
# Feed fetcher
# ---------------------------------------------------------------------------

async def fetch_feed(session: aiohttp.ClientSession, source: SourceConfig) -> list[NewsItem]:
    """Fetch one RSS/Atom feed and parse entries into NewsItems."""
    items: list[NewsItem] = []
    try:
        async with session.get(source.rss_url, timeout=aiohttp.ClientTimeout(total=30)) as resp:
            if resp.status != 200:
                logger.warning("Feed %s returned HTTP %d", source.key, resp.status)
                return items
            raw = await resp.text()
    except aiohttp.ClientError as exc:
        logger.warning("Network error fetching %s: %s", source.key, exc)
        return items
    except Exception as exc:
        logger.error("Unexpected error fetching %s: %s", source.key, exc)
        return items

    try:
        parsed = feedparser.parse(raw)
    except Exception as exc:
        logger.warning("feedparser error for %s: %s", source.key, exc)
        return items

    language = source.languages[0] if source.languages else "en"

    for entry in parsed.entries[:50]:  # cap per run to avoid bulk re-ingestion
        title = getattr(entry, "title", "").strip()
        summary = getattr(entry, "summary", "").strip()
        url = getattr(entry, "link", "").strip()
        pub_date = getattr(entry, "published", datetime.now(timezone.utc).isoformat())

        if not title or not url:
            continue

        content = summary or title

        try:
            tags = extract_topic_tags(title + " " + content)
        except Exception:
            tags = []

        items.append(NewsItem(
            id=_item_id(source.key, url),
            title=title,
            content=content,
            url=url,
            source_key=source.key,
            source_name=source.name,
            language=language,
            credibility=source.credibility,
            tier=source.tier,
            date=pub_date,
            topic_tags=tags,
        ))

    logger.info("Fetched %d items from %s", len(items), source.key)
    return items


# ---------------------------------------------------------------------------
# Qdrant upsert
# ---------------------------------------------------------------------------

async def ensure_collection(client: AsyncQdrantClient) -> None:
    """Create Qdrant collection if it does not exist."""
    try:
        collections = await client.get_collections()
        names = [c.name for c in collections.collections]
        if COLLECTION_NAME not in names:
            await client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
            )
            logger.info("Created Qdrant collection '%s'", COLLECTION_NAME)
    except Exception as exc:
        logger.error("Could not ensure Qdrant collection: %s", exc)
        raise


async def upsert_items(
    client: AsyncQdrantClient,
    model: SentenceTransformer,
    items: list[NewsItem],
) -> int:
    """Embed and upsert items into Qdrant. Returns count successfully upserted."""
    if not items:
        return 0

    texts = [f"{it.title} {it.content[:200]}" for it in items]
    try:
        vectors = model.encode(texts, show_progress_bar=False)
        vectors = [v.tolist() for v in vectors]
    except Exception as exc:
        logger.error("Embedding failed: %s", exc)
        return 0

    points = [
        PointStruct(
            id=int(it.id, 16) % (2**63),   # Qdrant needs uint64
            vector=vec,
            payload={
                "title": it.title,
                "content": it.content,
                "source": it.source_key,
                "source_name": it.source_name,
                "url": it.url,
                "date": it.date,
                "language": it.language,
                "topic_tags": it.topic_tags,
                "credibility": it.credibility,
                "tier": it.tier,
                "ingested_at": it.ingested_at,
            },
        )
        for it, vec in zip(items, vectors, strict=False)
    ]

    try:
        result = await client.upsert(collection_name=COLLECTION_NAME, points=points)
        if result.status == UpdateStatus.COMPLETED:
            logger.info("Upserted %d points into Qdrant", len(points))
            return len(points)
        logger.warning("Qdrant upsert status: %s", result.status)
        return 0
    except Exception as exc:
        logger.error("Qdrant upsert failed: %s", exc)
        return 0


# ---------------------------------------------------------------------------
# Main ingestion run
# ---------------------------------------------------------------------------

async def run_ingestion() -> None:
    """One full ingestion pass across all registered Tier 1/1.5/2 general news feeds."""
    logger.info("Starting general news ingestion run at %s", datetime.now(timezone.utc).isoformat())

    try:
        model = SentenceTransformer(EMBEDDING_MODEL)
    except Exception as exc:
        logger.error("Could not load embedding model: %s", exc)
        return

    try:
        qdrant = AsyncQdrantClient(url=QDRANT_URL)
        await ensure_collection(qdrant)
    except Exception as exc:
        logger.error("Qdrant unavailable, skipping ingestion: %s", exc)
        return

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
        )
    }
    connector = aiohttp.TCPConnector(limit=10, ssl=False)
    async with aiohttp.ClientSession(connector=connector, headers=headers) as session:
        tasks = [fetch_feed(session, source) for source in GENERAL_NEWS_SOURCES]
        results = await asyncio.gather(*tasks, return_exceptions=True)

    all_items: list[NewsItem] = []
    for r in results:
        if isinstance(r, list):
            all_items.extend(r)
        else:
            logger.warning("Feed fetch raised exception: %s", r)

    logger.info("Total items fetched: %d", len(all_items))

    total_upserted = await upsert_items(qdrant, model, all_items)
    logger.info("Ingestion run complete. Upserted: %d", total_upserted)

    await qdrant.close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='{"time":"%(asctime)s","level":"%(levelname)s","msg":%(message)s}',
    )
    asyncio.run(run_ingestion())
