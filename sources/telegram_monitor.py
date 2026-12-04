"""
Telegram public-channel monitor — dual-purpose day-one file.
  Job A (operational): scores new channel posts via the detector pipeline.
  Job B (accumulation): records every post + forward chain as ShareEdges in
         the graph store so the TGNN has months of real propagation data.

India platform note: Telegram is India's #2 fake-news vector and the ONLY
major vector with a free API (Twitter/X now requires a paid tier — this file
replaces twitter_stream.py as the primary edge recorder, an approved plan
amendment; twitter_stream.py remains ready if API access ever materialises).
Forward chains between channels are real propagation edges; channel subscriber
counts stand in for follower reach. WhatsApp (#1) has no API for anyone —
that blind spot is permanent and documented.

Graph accumulation note: edges written here are permanent historical training
signal for the Phase 6 TGNN. Never delete or truncate the graph store.

Setup (free):
  1. https://my.telegram.org → API Development Tools → create app
  2. Set env vars TELEGRAM_API_ID and TELEGRAM_API_HASH
  3. First run prompts for your phone number + login code (one time);
     the session persists in data/telegram.session afterwards.

Run:  python sources/telegram_monitor.py
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
from datetime import datetime, timezone
from typing import Any, Optional

from sources.twitter_stream import (
    GraphStoreWriter,
    NewsNode,
    ShareEdge,
    UserNode,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config (all from environment — never hardcoded)
# ---------------------------------------------------------------------------

TELEGRAM_API_ID: Optional[str] = os.getenv("TELEGRAM_API_ID")
TELEGRAM_API_HASH: Optional[str] = os.getenv("TELEGRAM_API_HASH")
SESSION_PATH = os.getenv("TELEGRAM_SESSION_PATH", "data/telegram")

# Public channels to monitor. Curate over time — mix of high-traffic Indian
# news aggregators and channels known to relay viral/unverified content.
# Override with TELEGRAM_CHANNELS="@chan1,@chan2" env var.
DEFAULT_CHANNELS = [
    "@aajtak",            # Aaj Tak (Hindi news, Tier 2)
    "@ndtv",              # NDTV
    "@TimesofIndia",      # Times of India
    "@dainik_bhaskar",    # Dainik Bhaskar (Hindi)
    "@zeenews",           # Zee News (Hindi)
    "@abplive",           # ABP Live (Hindi)
]
CHANNELS: list[str] = [
    c.strip() for c in os.getenv("TELEGRAM_CHANNELS", ",".join(DEFAULT_CHANNELS)).split(",")
    if c.strip()
]

# Refresh channel metadata (subscriber counts) this often
CHANNEL_META_REFRESH_SECONDS = 6 * 3600
EDGE_FLUSH_INTERVAL_SECONDS = 600   # flush JSONL buffer every 10 min when Neo4j absent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def message_to_news_id(channel_id: int, message_id: int) -> str:
    return hashlib.sha256(f"telegram:{channel_id}:{message_id}".encode()).hexdigest()[:16]


def channel_to_user_id(channel_id: int) -> str:
    return f"tg_channel_{channel_id}"


def detect_language_safe(text: str) -> str:
    """Use the shared language detector when available; default to 'hi'
    (most monitored channels are Hindi) when nlp/ is absent at day one."""
    try:
        from nlp.language_detector import annotate_language
        lang, _coverage = annotate_language(text)
        return lang
    except Exception:
        return "hi"


def extract_topic_tags_safe(text: str) -> list[str]:
    try:
        from config.settings import HIGH_RISK_TOPICS
        lower = text.lower()
        return [
            topic for topic, keywords in HIGH_RISK_TOPICS.items()
            if any(kw.lower() in lower for kw in keywords)
        ]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Monitor
# ---------------------------------------------------------------------------

class TelegramMonitor:
    def __init__(self) -> None:
        self._client: Any = None
        self._graph = GraphStoreWriter()
        # channel_id → (subscriber_count, refreshed_at_monotonic)
        self._channel_meta: dict[int, tuple[int, float]] = {}

    # -- lifecycle ----------------------------------------------------------

    async def start(self) -> bool:
        if not TELEGRAM_API_ID or not TELEGRAM_API_HASH:
            logger.error(
                "TELEGRAM_API_ID / TELEGRAM_API_HASH not set. "
                "Get free credentials at https://my.telegram.org and export them."
            )
            return False

        try:
            from telethon import TelegramClient, events
        except ImportError:
            logger.error("telethon not installed: pip install telethon")
            return False

        os.makedirs(os.path.dirname(SESSION_PATH) or ".", exist_ok=True)
        self._client = TelegramClient(SESSION_PATH, int(TELEGRAM_API_ID), TELEGRAM_API_HASH)

        try:
            await self._client.start()   # first run: interactive phone login
        except Exception as exc:
            logger.error("Telegram login failed: %s", exc)
            return False

        await self._graph.connect()

        self._client.add_event_handler(
            self._on_new_message, events.NewMessage(chats=CHANNELS)
        )
        logger.info("TelegramMonitor listening on %d channels: %s", len(CHANNELS), CHANNELS)
        return True

    async def run_forever(self) -> None:
        """Main loop: Telethon event loop + periodic edge-buffer flush."""
        flush_task = asyncio.create_task(self._flush_loop())
        try:
            await self._client.run_until_disconnected()
        finally:
            flush_task.cancel()
            await self._graph.close()

    async def _flush_loop(self) -> None:
        while True:
            await asyncio.sleep(EDGE_FLUSH_INTERVAL_SECONDS)
            try:
                await self._graph.flush_in_memory("data/graph_edges_buffer.jsonl")
            except Exception as exc:
                logger.warning("Edge flush failed: %s", exc)

    # -- channel metadata ----------------------------------------------------

    async def _get_subscribers(self, channel_id: int, entity: Any) -> int:
        """Cached subscriber count — reach proxy for ShareEdge."""
        import time
        cached = self._channel_meta.get(channel_id)
        if cached and (time.monotonic() - cached[1]) < CHANNEL_META_REFRESH_SECONDS:
            return cached[0]
        try:
            full = await self._client.get_entity(entity)
            count = getattr(full, "participants_count", 0) or 0
        except Exception:
            count = cached[0] if cached else 0
        import time as _t
        self._channel_meta[channel_id] = (count, _t.monotonic())
        return count

    # -- event handler (Jobs A + B) -------------------------------------------

    async def _on_new_message(self, event: Any) -> None:
        """Record the post as a ShareEdge (Job B), then score it (Job A).
        Never raises — a bad message must not kill the monitor."""
        try:
            msg = event.message
            text = (msg.message or "").strip()
            if len(text) < 20:    # skip stickers/media-only/very short posts
                return

            chat = await event.get_chat()
            channel_id = chat.id
            channel_name = getattr(chat, "username", None) or getattr(chat, "title", str(channel_id))
            subscribers = await self._get_subscribers(channel_id, chat)
            now = msg.date or datetime.now(timezone.utc)

            language = detect_language_safe(text)
            news = NewsNode(
                id=message_to_news_id(channel_id, msg.id),
                title=text[:200],
                source_tier=3,                  # Telegram channel = unverified social
                published_at=now,
                language=language,
                topic_tags=extract_topic_tags_safe(text),
            )
            poster = UserNode(
                id=channel_to_user_id(channel_id),
                platform="telegram",
                followers=subscribers,
                verified=bool(getattr(chat, "verified", False)),
            )

            # Edge 1: the channel posted this story
            await self._graph.write_share_edge(poster, news, ShareEdge(
                src_user_id=poster.id,
                dst_news_id=news.id,
                timestamp=now,
                platform="telegram",
                share_type="post",
                reach=subscribers,
            ))

            # Edge 2: forward chain — the real propagation signal.
            # If this message was forwarded from another channel, the ORIGIN
            # channel → news edge captures cross-channel spread.
            fwd = getattr(msg, "fwd_from", None)
            origin_id = getattr(getattr(fwd, "from_id", None), "channel_id", None) if fwd else None
            if origin_id:
                origin = UserNode(
                    id=channel_to_user_id(origin_id),
                    platform="telegram",
                )
                fwd_date = getattr(fwd, "date", None) or now
                await self._graph.write_share_edge(origin, news, ShareEdge(
                    src_user_id=origin.id,
                    dst_news_id=news.id,
                    timestamp=fwd_date,
                    platform="telegram",
                    share_type="forward",
                    reach=subscribers,
                ))

            logger.info(
                "[%s] %s edge(s) recorded: %.60s…",
                channel_name, "2" if origin_id else "1", text,
            )

            # Job A: live scoring (graceful skip if pipeline deps absent)
            await self._score_message(news, text, channel_name)

        except Exception as exc:
            logger.warning("Message handling failed (continuing): %s", exc)

    async def _score_message(self, news: NewsNode, text: str, channel_name: str) -> None:
        try:
            from pipeline import process_item
            from sources.fetcher import NewsItem
        except Exception:
            return   # pipeline not available in this process — accumulation-only mode

        try:
            item = NewsItem(
                id=news.id,
                title=news.title,
                content=text,
                url=f"https://t.me/{channel_name}",
                source_key="telegram_channel",
                source_name=f"Telegram: {channel_name}",
                source_credibility=0.20,
                source_tier=3,
                published_at=news.published_at,
                language=news.language,
            )
            result = await process_item(item)
            logger.info("Scored [%s]: %s (%.2f)", channel_name, result.label, result.final_score)
        except Exception as exc:
            logger.warning("Live scoring failed (edges still recorded): %s", exc)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def main() -> None:
    monitor = TelegramMonitor()
    if await monitor.start():
        await monitor.run_forever()
    else:
        logger.error("TelegramMonitor could not start; see errors above.")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    asyncio.run(main())
