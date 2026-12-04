"""
Historical backfill of fact-checker archives into the Qdrant RAG knowledge base.

Two strategies:
  - WordPress REST API (/wp-json/wp/v2/posts) for sites that expose it
    (AltNews EN, Factly EN, Newschecker EN/HI)
  - Paginated RSS (?paged=N) for sites without WP API
    (BOOM EN/BN, Vishvas HI/EN, AltNews HI)

Reuses the same ID scheme, embedding model, Qdrant collection, and FactCheckItem
from rag/ingester.py so points are idempotent — re-runs deduplicate automatically.

Checkpoints progress per source+page in data/backfill_checkpoint.json so a crash
or Ctrl-C resumes from where it left off. Embeds in batches of 64 for CPU safety.

Run:  python -m rag.backfill [--max-pages 5] [--batch-size 64] [--delay 2.0]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import sys
from datetime import datetime, timezone
from html import unescape
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import aiohttp
from rag.ingester import (
    EMBEDDING_MODEL,
    LANG_COVERAGE,
    QDRANT_URL,
    FactCheckItem,
    _item_id,
    ensure_collection,
    extract_topic_tags,
    extract_verdict,
    upsert_items,
)

# See rag/ingester.py: keep heavy ML/vector-store deps out of module scope so the
# pure WP-category/verdict helpers in this module import without a torch install.
if TYPE_CHECKING:
    from qdrant_client import AsyncQdrantClient
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

CHECKPOINT_PATH = Path("data/backfill_checkpoint.json")
LOG_PATH = Path("logs/backfill.log")
EMBED_BATCH_SIZE = 64

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}

_HTML_TAG_RE = re.compile(r"<[^>]+>")


def strip_html(html: str) -> str:
    return unescape(_HTML_TAG_RE.sub("", html)).strip()


# ---------------------------------------------------------------------------
# WP REST API category-to-verdict mapping (more reliable than title keywords)
# ---------------------------------------------------------------------------

_WP_VERDICT_CATEGORIES = {
    "fake", "false", "misleading", "misinformation", "hoax",
    "partly false", "partly true", "fact check", "debunk",
    "true", "verified", "correct",
    "झूठ", "फर्जी", "भ्रामक", "सच",
}


def verdict_from_wp_categories(categories: list[str], title: str, content: str) -> str:
    cats_lower = " ".join(c.lower() for c in categories)
    fake_signals = {"fake", "false", "misleading", "misinformation", "hoax", "debunk",
                    "partly false", "झूठ", "फर्जी", "भ्रामक"}
    real_signals = {"true", "verified", "correct", "partly true", "सच"}
    for sig in fake_signals:
        if sig in cats_lower:
            return "fake"
    for sig in real_signals:
        if sig in cats_lower:
            return "real"
    return extract_verdict(title, content)


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------

def load_checkpoint() -> dict:
    if CHECKPOINT_PATH.exists():
        return json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
    return {}


def save_checkpoint(data: dict) -> None:
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Source registry for backfill
# ---------------------------------------------------------------------------

class BackfillSource:
    def __init__(
        self,
        key: str,
        name: str,
        language: str,
        credibility: float,
        tier: int,
        wp_api_url: Optional[str] = None,
        rss_paged_url: Optional[str] = None,
        max_rss_pages: int = 2000,
    ):
        self.key = key
        self.name = name
        self.language = language
        self.credibility = credibility
        self.tier = tier
        self.wp_api_url = wp_api_url
        self.rss_paged_url = rss_paged_url
        self.max_rss_pages = max_rss_pages


BACKFILL_SOURCES = [
    BackfillSource(
        "altnews_en", "AltNews", "en", 0.97, 0,
        wp_api_url="https://www.altnews.in/wp-json/wp/v2/posts",
    ),
    BackfillSource(
        "altnews_hi", "AltNews Hindi", "hi", 0.97, 0,
        rss_paged_url="https://www.altnews.in/hindi/feed/?paged={}",
    ),
    BackfillSource(
        # boom_en/boom_bn pagination doesn't work — every ?paged=N (RSS or HTML
        # archive) silently re-serves the same latest window, never a real
        # older page or an end-of-archive signal. Checkpointed 99999 (skip);
        # only the ingester's per-poll window can be improved, not depth.
        "boom_en", "BOOM Live", "en", 0.96, 0,
        rss_paged_url="https://www.boomlive.in/fact-check/feed?paged={}",
    ),
    BackfillSource(
        "boom_bn", "BOOM Bengali", "bn", 0.96, 0,
        rss_paged_url="https://bangla.boomlive.in/feed?paged={}",
    ),
    BackfillSource(
        "factly_en", "Factly", "en", 0.95, 0,
        wp_api_url="https://factly.in/wp-json/wp/v2/posts",
    ),
    BackfillSource(
        "factly_te", "Factly Telugu", "te", 0.95, 0,
        rss_paged_url="https://factly.in/category/telugu/feed/?paged={}",
    ),
    BackfillSource(
        "vishvas_hi", "Vishvas News", "hi", 0.93, 0,
        rss_paged_url="https://www.vishvasnews.com/feed/?paged={}",
    ),
    BackfillSource(
        "vishvas_en", "Vishvas News EN", "en", 0.93, 0,
        rss_paged_url="https://www.vishvasnews.com/english/feed/?paged={}",
    ),
    BackfillSource(
        "newschecker_en", "Newschecker", "en", 0.93, 0,
        wp_api_url="https://newschecker.in/wp-json/wp/v2/posts",
    ),
    BackfillSource(
        "newschecker_hi", "Newschecker Hindi", "hi", 0.93, 0,
        wp_api_url="https://newschecker.in/hi/wp-json/wp/v2/posts",
    ),
    BackfillSource(
        "factcrescendo_en", "Fact Crescendo", "en", 0.94, 0,
        rss_paged_url="https://english.factcrescendo.com/feed/?paged={}",
    ),
    BackfillSource(
        "factcrescendo_ta", "Fact Crescendo Tamil", "ta", 0.94, 0,
        rss_paged_url="https://tamil.factcrescendo.com/feed/?paged={}",
    ),
    BackfillSource(
        "factcrescendo_mr", "Fact Crescendo Marathi", "mr", 0.94, 0,
        rss_paged_url="https://marathi.factcrescendo.com/feed/?paged={}",
    ),
    BackfillSource(
        "factcrescendo_gu", "Fact Crescendo Gujarati", "gu", 0.94, 0,
        rss_paged_url="https://gujarati.factcrescendo.com/feed/?paged={}",
    ),
]


# ---------------------------------------------------------------------------
# WP REST API fetcher
# ---------------------------------------------------------------------------

async def fetch_wp_page(
    session: aiohttp.ClientSession,
    src: BackfillSource,
    page: int,
    per_page: int = 100,
) -> tuple[list[FactCheckItem], int]:
    """Fetch one page from WP REST API. Returns (items, total_pages)."""
    url = f"{src.wp_api_url}?per_page={per_page}&page={page}"
    coverage = LANG_COVERAGE.get(src.language, "none")
    items: list[FactCheckItem] = []

    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=60)) as resp:
            if resp.status == 400:
                return items, 0
            if resp.status != 200:
                logger.warning("[%s] WP API page %d returned HTTP %d", src.key, page, resp.status)
                return items, -1
            total_pages = int(resp.headers.get("X-WP-TotalPages", "0"))
            posts = await resp.json()
    except Exception as exc:
        logger.warning("[%s] WP API page %d error: %s", src.key, page, exc)
        return items, -1

    for post in posts:
        title = strip_html(post.get("title", {}).get("rendered", ""))
        content_html = post.get("content", {}).get("rendered", "")
        excerpt_html = post.get("excerpt", {}).get("rendered", "")
        content = strip_html(content_html)[:2000] or strip_html(excerpt_html)[:2000] or title
        link = post.get("link", "")
        date = post.get("date_gmt", "") + "+00:00" if post.get("date_gmt") else datetime.now(timezone.utc).isoformat()

        if not title or not link:
            continue

        cat_names = []
        for term_list in post.get("_embedded", {}).get("wp:term", []):
            if isinstance(term_list, list):
                for term in term_list:
                    if isinstance(term, dict):
                        cat_names.append(term.get("name", ""))

        verdict = verdict_from_wp_categories(cat_names, title, content) if cat_names else extract_verdict(title, content)

        try:
            tags = extract_topic_tags(title + " " + content[:500])
        except Exception:
            tags = []

        items.append(FactCheckItem(
            id=_item_id(src.key, link),
            title=title,
            content=content,
            url=link,
            source_key=src.key,
            source_name=src.name,
            verdict=verdict,
            language=src.language,
            rag_language_coverage=coverage,
            credibility=src.credibility,
            tier=src.tier,
            date=date,
            topic_tags=tags,
        ))

    return items, total_pages


# ---------------------------------------------------------------------------
# RSS paged fetcher
# ---------------------------------------------------------------------------

async def fetch_rss_page(
    session: aiohttp.ClientSession,
    src: BackfillSource,
    page: int,
) -> list[FactCheckItem]:
    """Fetch one RSS page. Returns empty list when page is beyond last."""
    import feedparser

    url = src.rss_paged_url.format(page)
    coverage = LANG_COVERAGE.get(src.language, "none")
    items: list[FactCheckItem] = []

    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=30)) as resp:
            if resp.status == 404:
                return items
            if resp.status != 200:
                logger.warning("[%s] RSS page %d returned HTTP %d", src.key, page, resp.status)
                return items
            raw = await resp.text()
    except Exception as exc:
        logger.warning("[%s] RSS page %d error: %s", src.key, page, exc)
        return items

    parsed = feedparser.parse(raw)
    if not parsed.entries:
        return items

    for entry in parsed.entries:
        title = getattr(entry, "title", "").strip()
        summary = getattr(entry, "summary", "").strip()
        link = getattr(entry, "link", "").strip()
        pub_date = getattr(entry, "published", datetime.now(timezone.utc).isoformat())

        if not title or not link:
            continue

        content = summary or title
        verdict = extract_verdict(title, content)

        try:
            tags = extract_topic_tags(title + " " + content[:500])
        except Exception:
            tags = []

        items.append(FactCheckItem(
            id=_item_id(src.key, link),
            title=title,
            content=content,
            url=link,
            source_key=src.key,
            source_name=src.name,
            verdict=verdict,
            language=src.language,
            rag_language_coverage=coverage,
            credibility=src.credibility,
            tier=src.tier,
            date=pub_date,
            topic_tags=tags,
        ))

    return items


# ---------------------------------------------------------------------------
# Per-source backfill
# ---------------------------------------------------------------------------

async def backfill_source(
    session: aiohttp.ClientSession,
    qdrant: "AsyncQdrantClient",
    model: "SentenceTransformer",
    src: BackfillSource,
    checkpoint: dict,
    max_pages: int,
    delay: float,
) -> int:
    """Backfill one source. Returns total items upserted."""
    ck_key = src.key
    last_done = checkpoint.get(ck_key, 0)
    if last_done >= 99999:
        logger.info("[%s] Marked as complete in checkpoint, skipping", src.key)
        return 0
    start_page = last_done + 1
    total_upserted = 0
    page = start_page
    seen_ids: set[str] = set()

    if src.wp_api_url:
        logger.info("[%s] Backfilling via WP API starting page %d", src.key, page)
        while page <= (start_page + max_pages - 1):
            items, total_pages = await fetch_wp_page(session, src, page)
            if total_pages == 0 or not items:
                logger.info("[%s] No more pages at page %d", src.key, page)
                break
            if total_pages == -1:
                logger.warning("[%s] Error on page %d, stopping source", src.key, page)
                break
            if all(it.id in seen_ids for it in items):
                logger.info("[%s] Page %d is entirely already-seen items — pagination "
                            "isn't advancing, stopping", src.key, page)
                break
            seen_ids.update(it.id for it in items)

            upserted = await upsert_items(qdrant, model, items)
            total_upserted += upserted
            checkpoint[ck_key] = page
            save_checkpoint(checkpoint)
            logger.info("[%s] Page %d/%d: %d items, %d upserted (total: %d)",
                        src.key, page, total_pages, len(items), upserted, total_upserted)

            if page >= total_pages:
                break
            page += 1
            await asyncio.sleep(delay)

    elif src.rss_paged_url:
        rss_cap = min(max_pages, src.max_rss_pages)
        logger.info("[%s] Backfilling via RSS paged starting page %d (max %d)", src.key, page, rss_cap)
        consecutive_empty = 0
        while page <= (start_page + rss_cap - 1):
            items = await fetch_rss_page(session, src, page)
            if not items or all(it.id in seen_ids for it in items):
                if items:
                    logger.info("[%s] Page %d is entirely already-seen items — "
                                "pagination isn't advancing, treating as empty", src.key, page)
                consecutive_empty += 1
                if consecutive_empty >= 3:
                    logger.info("[%s] 3 consecutive empty/stuck pages, stopping", src.key)
                    break
                page += 1
                await asyncio.sleep(delay)
                continue

            consecutive_empty = 0
            seen_ids.update(it.id for it in items)
            upserted = await upsert_items(qdrant, model, items)
            total_upserted += upserted
            checkpoint[ck_key] = page
            save_checkpoint(checkpoint)
            logger.info("[%s] Page %d: %d items, %d upserted (total: %d)",
                        src.key, page, len(items), upserted, total_upserted)

            page += 1
            await asyncio.sleep(delay)

    return total_upserted


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def run_backfill(max_pages: int = 999, delay: float = 2.0) -> None:
    logger.info("=== Backfill starting at %s ===", datetime.now(timezone.utc).isoformat())
    logger.info("Max pages per source: %d, delay: %.1fs", max_pages, delay)

    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(EMBEDDING_MODEL)
    except Exception as exc:
        logger.error("Could not load embedding model: %s", exc)
        return

    try:
        from qdrant_client import AsyncQdrantClient

        qdrant = AsyncQdrantClient(url=QDRANT_URL)
        await ensure_collection(qdrant)
    except Exception as exc:
        logger.error("Qdrant unavailable: %s", exc)
        return

    checkpoint = load_checkpoint()
    connector = aiohttp.TCPConnector(limit=5)
    grand_total = 0

    async with aiohttp.ClientSession(connector=connector, headers=HEADERS) as session:
        for src in BACKFILL_SOURCES:
            try:
                count = await backfill_source(session, qdrant, model, src, checkpoint, max_pages, delay)
                grand_total += count
                logger.info("[%s] Done — %d upserted this run", src.key, count)
            except Exception as exc:
                logger.error("[%s] Failed: %s (continuing with next source)", src.key, exc)

    await qdrant.close()
    logger.info("=== Backfill complete. Grand total upserted: %d ===", grand_total)


def main():
    parser = argparse.ArgumentParser(description="Backfill fact-checker archives into Qdrant")
    parser.add_argument("--max-pages", type=int, default=999, help="Max pages per source (default: all)")
    parser.add_argument("--delay", type=float, default=2.0, help="Seconds between page fetches (default: 2.0)")
    parser.add_argument("--reset", action="store_true", help="Clear checkpoint and start from page 1")
    args = parser.parse_args()

    if args.reset and CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()
        print("Checkpoint cleared.")

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(LOG_PATH, encoding="utf-8"),
        ],
    )

    asyncio.run(run_backfill(max_pages=args.max_pages, delay=args.delay))


if __name__ == "__main__":
    main()
