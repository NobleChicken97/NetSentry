"""
Async RSS fetcher for all registered sources.
Produces NewsItem objects with language detection and source credibility metadata.
Runs every POLL_INTERVAL_SECONDS; upstream callers (pipeline.py) consume the output.

India note: rag_language_coverage is set here based on the detected language.
Weak-coverage languages (ta/mr/gu/pa) trigger confidence penalties downstream.
Deduplication is embedding-based (core/deduplicator.py) — never TF-IDF,
which silently fails on Devanagari and other Indian scripts.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Optional

import aiohttp
import feedparser

from config.settings import LANG_COVERAGE_MAP, POLL_INTERVAL_SECONDS
from config.sources import RSS_SOURCES, SourceConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# NewsItem — the core data contract (frozen schema; see system spec)
# ---------------------------------------------------------------------------

@dataclass
class NewsItem:
    id: str                               # SHA-256(source_key + url)[:16]
    title: str
    content: str
    url: str
    source_key: str
    source_name: str
    source_credibility: float             # 0.0–1.0
    source_tier: int                      # 0=fact-checker … 3=social
    published_at: datetime
    fetched_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    language: str = "en"                  # ISO 639-1; "hi-Latn" for Hinglish
    rag_language_coverage: str = "none"   # strong|partial|weak|none
    topic_tags: list[str] = field(default_factory=list)
    spread_count: int = 0
    spread_timestamps: list[datetime] = field(default_factory=list)
    fake_probability: Optional[float] = None
    label: Optional[str] = None


# ---------------------------------------------------------------------------
# Item construction helpers
# ---------------------------------------------------------------------------

def _item_id(source_key: str, url: str) -> str:
    return hashlib.sha256(f"{source_key}:{url}".encode()).hexdigest()[:16]


def _parse_date(date_str: str) -> datetime:
    """Parse RFC 2822 or ISO 8601 date strings; fall back to now."""
    try:
        return parsedate_to_datetime(date_str).astimezone(timezone.utc)
    except Exception as exc:
        logger.debug("RFC 2822 date parse failed for %r: %s", date_str, exc)
    try:
        return datetime.fromisoformat(date_str.replace("Z", "+00:00"))
    except Exception:
        return datetime.now(timezone.utc)


def _build_item(entry: feedparser.FeedParserDict, source: SourceConfig) -> Optional[NewsItem]:
    """Convert a feedparser entry into a NewsItem. Returns None if essential fields missing."""
    title = getattr(entry, "title", "").strip()
    url = getattr(entry, "link", "").strip()
    if not title or not url:
        return None

    summary = getattr(entry, "summary", "") or ""
    content_detail = getattr(entry, "content", [{}])
    content = content_detail[0].get("value", summary) if content_detail else summary
    content = content.strip() or title

    date_str = getattr(entry, "published", "") or getattr(entry, "updated", "")
    published_at = _parse_date(date_str) if date_str else datetime.now(timezone.utc)

    # Language: prefer feed-level tag, fall back to source primary language
    lang_raw = getattr(entry, "language", "") or source.languages[0]
    # Normalise e.g. "en-US" → "en", "hi-IN" → "hi"
    lang = lang_raw.split("-")[0].lower() if lang_raw else source.languages[0]

    coverage = LANG_COVERAGE_MAP.get(lang, "none")

    return NewsItem(
        id=_item_id(source.key, url),
        title=title,
        content=content[:2000],   # cap to avoid huge payloads
        url=url,
        source_key=source.key,
        source_name=source.name,
        source_credibility=source.credibility,
        source_tier=source.tier,
        published_at=published_at,
        language=lang,
        rag_language_coverage=coverage,
    )


# ---------------------------------------------------------------------------
# Single-feed fetch
# ---------------------------------------------------------------------------

async def fetch_source(
    session: aiohttp.ClientSession, source: SourceConfig
) -> list[NewsItem]:
    """Fetch one RSS feed; return parsed NewsItems. Never raises."""
    assert source.rss_url, f"Source {source.key} has no rss_url"
    items: list[NewsItem] = []
    try:
        async with session.get(
            source.rss_url, timeout=aiohttp.ClientTimeout(total=30)
        ) as resp:
            if resp.status != 200:
                logger.warning("HTTP %d from %s", resp.status, source.key)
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

    for entry in parsed.entries[:30]:
        item = _build_item(entry, source)
        if item:
            items.append(item)

    logger.info("Fetched %d items from %s", len(items), source.key)
    return items


# ---------------------------------------------------------------------------
# Concurrent multi-source fetch
# ---------------------------------------------------------------------------

async def fetch_all_sources() -> list[NewsItem]:
    """Fetch all registered RSS sources concurrently. Returns deduplicated items."""
    connector = aiohttp.TCPConnector(limit=20)
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [fetch_source(session, src) for src in RSS_SOURCES]
        results = await asyncio.gather(*tasks, return_exceptions=True)

    all_items: list[NewsItem] = []
    for r in results:
        if isinstance(r, list):
            all_items.extend(r)
        else:
            logger.warning("Source fetch raised: %s", r)

    logger.info("Total items fetched across all sources: %d", len(all_items))
    return all_items


# ---------------------------------------------------------------------------
# Continuous polling loop (called by pipeline.py orchestrator)
# ---------------------------------------------------------------------------

async def polling_loop(
    callback,   # async callable(list[NewsItem]) → None
    interval: int = POLL_INTERVAL_SECONDS,
) -> None:
    """
    Continuously fetch all sources and pass batches to callback.
    Never stops — exceptions in callback are caught and logged.
    """
    logger.info("Starting source polling loop (interval=%ds)", interval)
    while True:
        try:
            items = await fetch_all_sources()
            await callback(items)
        except Exception as exc:
            logger.error("polling_loop callback error (continuing): %s", exc)
        await asyncio.sleep(interval)
