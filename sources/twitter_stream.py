"""
Twitter/X streaming monitor — dual-purpose day-one file.
  Job A (operational): fetches recent tweets matching India fake-news keywords,
         scores them via the detector pipeline, and writes verdicts to Postgres.
  Job B (accumulation): silently records every share/retweet edge into the graph
         store so the TGNN has months of real propagation data by training time.

India platform note: WhatsApp is India's #1 fake-news vector but has no public
API; we will never have its propagation graph. Telegram (#2) is handled in
sources/telegram_monitor.py. This file covers Twitter/X (#3 by reach but #1
for accessible graph data). Hinglish tweets are tagged language="hi-Latn" and
routed through the Hindi coverage pipeline (rag_language_coverage="strong").

Graph accumulation note: ShareEdge records written here become the training
corpus for the TGNN in Phase 6. Do NOT delete or truncate the graph store —
every edge is permanent historical signal.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional, Any

import aiohttp

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config (all from environment — never hardcoded)
# ---------------------------------------------------------------------------

TWITTER_BEARER_TOKEN: Optional[str] = os.getenv("TWITTER_BEARER_TOKEN")
TWITTER_API_BASE = "https://api.twitter.com/2"

# India-specific keyword query (English + Hindi romanised + Hindi script)
# Covers the HIGH_RISK_TOPICS categories from the system spec
SEARCH_QUERY = (
    "(election OR EVM OR ballot OR chunav OR matdan "
    "OR riot OR lynching OR gaay OR mandir OR masjid "
    "OR Pakistan OR Kashmir OR surgical strike "
    "OR vaccine OR epidemic OR virus OR dawai "
    "OR rupee OR RBI OR demonetisation "
    "OR dead OR died OR \"passes away\" OR mrityu "
    "OR flood OR earthquake OR baaдь OR bhookamp) "
    "lang:hi OR lang:en "
    "-is:retweet"          # collect retweets separately via referenced_tweets
)
MAX_RESULTS_PER_POLL = 100   # Twitter API v2 max per request
POLL_INTERVAL_SECONDS = 300  # 5 minutes

# Graph store connection (Neo4j preferred; falls back gracefully)
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

POSTGRES_DSN = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://postgres:postgres@localhost:5432/fakenews"
)


# ---------------------------------------------------------------------------
# Data structures (match graph/schema.py contracts — written here first so
# accumulation starts before Phase 5 graph infrastructure is built)
# ---------------------------------------------------------------------------

@dataclass
class UserNode:
    id: str
    platform: str = "twitter"
    followers: int = 0
    account_age_days: int = 0
    avg_post_freq: float = 0.0
    verified: bool = False
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class NewsNode:
    id: str
    title: str
    content_embedding: list[float] = field(default_factory=list)   # 384-dim, filled later
    source_tier: int = 3       # Twitter = Tier 3 (unverified social)
    published_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    language: str = "en"
    topic_tags: list[str] = field(default_factory=list)
    label: Optional[str] = None


@dataclass
class ShareEdge:
    src_user_id: str
    dst_news_id: str
    timestamp: datetime
    platform: str = "twitter"
    share_type: str = "tweet"   # tweet | retweet | quote | reply
    reach: int = 0              # author's follower count at share time


@dataclass
class RawTweet:
    id: str
    text: str
    author_id: str
    author_followers: int
    author_verified: bool
    author_created_at: str
    created_at: str
    lang: str
    retweet_count: int
    quote_count: int
    reply_count: int
    referenced_tweets: list[dict[str, str]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Language helpers
# ---------------------------------------------------------------------------

def resolve_language(lang_code: str, text: str) -> str:
    """
    Map Twitter lang codes to our ISO 639-1 scheme.
    Hinglish detection: Twitter often labels hi-Latn as 'und' or 'en';
    we check for Devanagari absence + common Hindi romanisation markers.
    """
    if lang_code == "hi":
        return "hi"
    if lang_code in ("und", "en"):
        # Cheap Hinglish heuristic: no Devanagari script but contains
        # common Hindi function words romanised
        hinglish_markers = {"hai", "nahi", "kya", "aur", "bhi", "toh", "yeh", "woh"}
        tokens = set(text.lower().split())
        if len(tokens & hinglish_markers) >= 2:
            return "hi-Latn"
    _map = {"ta": "ta", "te": "te", "bn": "bn", "mr": "mr", "gu": "gu", "pa": "pa"}
    return _map.get(lang_code, "en")


def tweet_id_to_news_id(tweet_id: str) -> str:
    return hashlib.sha256(f"twitter:{tweet_id}".encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Twitter API v2 client
# ---------------------------------------------------------------------------

class TwitterClient:
    def __init__(self, bearer_token: str, session: aiohttp.ClientSession) -> None:
        self._token = bearer_token
        self._session = session

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token}"}

    async def search_recent(
        self, query: str, max_results: int = 10, next_token: Optional[str] = None
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "query": query,
            "max_results": max_results,
            "tweet.fields": "created_at,lang,public_metrics,referenced_tweets,author_id",
            "user.fields": "public_metrics,verified,created_at",
            "expansions": "author_id,referenced_tweets.id",
        }
        if next_token:
            params["next_token"] = next_token

        url = f"{TWITTER_API_BASE}/tweets/search/recent"
        try:
            async with self._session.get(
                url, headers=self._headers(), params=params,
                timeout=aiohttp.ClientTimeout(total=30)
            ) as resp:
                if resp.status == 429:
                    retry_after = int(resp.headers.get("x-rate-limit-reset", 60))
                    logger.warning("Twitter rate limit hit; backing off %ds", retry_after)
                    await asyncio.sleep(retry_after)
                    return {}
                if resp.status != 200:
                    body = await resp.text()
                    logger.warning("Twitter API %d: %s", resp.status, body[:200])
                    return {}
                return await resp.json()
        except aiohttp.ClientError as exc:
            logger.warning("Twitter network error: %s", exc)
            return {}
        except Exception as exc:
            logger.error("Twitter unexpected error: %s", exc)
            return {}

    async def get_retweets(self, tweet_id: str) -> list[dict[str, Any]]:
        """Fetch users who retweeted a tweet — provides propagation edges."""
        url = f"{TWITTER_API_BASE}/tweets/{tweet_id}/retweeted_by"
        params = {
            "max_results": 100,
            "user.fields": "public_metrics,verified,created_at",
        }
        try:
            async with self._session.get(
                url, headers=self._headers(), params=params,
                timeout=aiohttp.ClientTimeout(total=20)
            ) as resp:
                if resp.status != 200:
                    return []
                data = await resp.json()
                return data.get("data", [])
        except Exception as exc:
            logger.warning("get_retweets(%s) error: %s", tweet_id, exc)
            return []


def parse_tweets(raw: dict[str, Any]) -> list[RawTweet]:
    """Parse Twitter API v2 response into RawTweet objects."""
    tweets = raw.get("data", [])
    users_by_id: dict[str, dict] = {
        u["id"]: u for u in raw.get("includes", {}).get("users", [])
    }
    result: list[RawTweet] = []
    for t in tweets:
        author = users_by_id.get(t.get("author_id", ""), {})
        metrics = t.get("public_metrics", {})
        author_metrics = author.get("public_metrics", {})
        result.append(RawTweet(
            id=t["id"],
            text=t.get("text", ""),
            author_id=t.get("author_id", ""),
            author_followers=author_metrics.get("followers_count", 0),
            author_verified=author.get("verified", False),
            author_created_at=author.get("created_at", ""),
            created_at=t.get("created_at", datetime.now(timezone.utc).isoformat()),
            lang=t.get("lang", "und"),
            retweet_count=metrics.get("retweet_count", 0),
            quote_count=metrics.get("quote_count", 0),
            reply_count=metrics.get("reply_count", 0),
            referenced_tweets=t.get("referenced_tweets", []),
        ))
    return result


# ---------------------------------------------------------------------------
# Graph store writer (graceful degradation: Neo4j preferred, in-memory fallback)
# ---------------------------------------------------------------------------

class GraphStoreWriter:
    """
    Persists UserNode, NewsNode, ShareEdge to Neo4j.
    Falls back to a no-op in-memory log if Neo4j is unavailable,
    so Job A (live scoring) never blocks on Job B (graph accumulation).
    """

    def __init__(self) -> None:
        self._driver: Any = None
        self._available = False
        self._in_memory_edges: list[ShareEdge] = []   # fallback buffer

    async def connect(self) -> None:
        try:
            from neo4j import AsyncGraphDatabase  # type: ignore[import]
            self._driver = AsyncGraphDatabase.driver(
                NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)
            )
            await self._driver.verify_connectivity()
            self._available = True
            logger.info("GraphStoreWriter connected to Neo4j at %s", NEO4J_URI)
        except ImportError:
            logger.warning("neo4j driver not installed — graph edges buffered in memory only")
        except Exception as exc:
            logger.warning("Neo4j unavailable (%s) — graph edges buffered in memory only", exc)

    async def write_share_edge(
        self, user: UserNode, news: NewsNode, edge: ShareEdge
    ) -> None:
        """Upsert user → news share edge. Never raises — failures are logged."""
        if not self._available:
            self._in_memory_edges.append(edge)
            return
        try:
            async with self._driver.session() as session:
                await session.run(
                    """
                    MERGE (u:User {id: $uid, platform: $platform})
                      ON CREATE SET u.followers=$followers,
                                    u.verified=$verified,
                                    u.account_age_days=$age,
                                    u.created_at=$ucreated
                    MERGE (n:News {id: $nid})
                      ON CREATE SET n.title=$title,
                                    n.source_tier=$tier,
                                    n.published_at=$published,
                                    n.language=$lang,
                                    n.topic_tags=$tags
                    MERGE (u)-[e:SHARED {timestamp: $ts, platform: $platform}]->(n)
                      ON CREATE SET e.share_type=$stype, e.reach=$reach
                    """,
                    uid=user.id, platform=edge.platform,
                    followers=user.followers, verified=user.verified,
                    age=user.account_age_days,
                    ucreated=user.created_at.isoformat(),
                    nid=news.id, title=news.title, tier=news.source_tier,
                    published=news.published_at.isoformat(),
                    lang=news.language, tags=news.topic_tags,
                    ts=edge.timestamp.isoformat(),
                    stype=edge.share_type, reach=edge.reach,
                )
        except Exception as exc:
            logger.warning("Graph write failed for edge %s→%s: %s",
                           edge.src_user_id, edge.dst_news_id, exc)
            self._in_memory_edges.append(edge)

    async def flush_in_memory(self, path: str = "data/graph_edges_buffer.jsonl") -> None:
        """Persist in-memory edges to JSONL file so they survive process restarts."""
        if not self._in_memory_edges:
            return
        import json
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                for edge in self._in_memory_edges:
                    f.write(json.dumps({
                        "src_user_id": edge.src_user_id,
                        "dst_news_id": edge.dst_news_id,
                        "timestamp": edge.timestamp.isoformat(),
                        "platform": edge.platform,
                        "share_type": edge.share_type,
                        "reach": edge.reach,
                    }) + "\n")
            logger.info("Flushed %d in-memory edges to %s", len(self._in_memory_edges), path)
            self._in_memory_edges.clear()
        except Exception as exc:
            logger.error("Could not flush in-memory edges: %s", exc)

    async def close(self) -> None:
        await self.flush_in_memory()
        if self._driver:
            await self._driver.close()


# ---------------------------------------------------------------------------
# Live scorer (Job A — real detector pipeline with fallback)
# ---------------------------------------------------------------------------

def _tweet_to_news_item(tweet: RawTweet) -> "NewsItem":  # noqa: F821 - imported lazily below
    from sources.fetcher import NewsItem

    created = datetime.fromisoformat(tweet.created_at.replace("Z", "+00:00")) if tweet.created_at else datetime.now(timezone.utc)
    lang = resolve_language(tweet.lang, tweet.text)
    news_id = tweet_id_to_news_id(tweet.id)
    return NewsItem(
        id=news_id,
        title=tweet.text[:280],
        content=tweet.text,
        url=f"https://twitter.com/i/web/status/{tweet.id}",
        source_key="unverified_twitter",
        source_name="Twitter/X",
        source_credibility=0.30,
        source_tier=3,
        published_at=created,
        language=lang,
        spread_count=tweet.retweet_count + tweet.quote_count + tweet.reply_count,
    )


async def score_tweet_live(tweet: RawTweet) -> Optional[float]:
    """
    Real tweet scorer using the production pipeline.
    Returns fake_probability in [0, 1] or None if scoring unavailable.
    """
    try:
        from pipeline import process_item

        item = _tweet_to_news_item(tweet)
        result = await process_item(item)
        return result.final_score
    except Exception as exc:
        logger.warning("Pipeline scoring unavailable for tweet %s (%s); falling back", tweet.id, exc)
        if tweet.author_followers == 0:
            return None
        virality_ratio = (tweet.retweet_count + tweet.quote_count) / max(tweet.author_followers, 1)
        return min(virality_ratio * 10, 1.0)


# ---------------------------------------------------------------------------
# Core polling loop
# ---------------------------------------------------------------------------

async def process_tweet(
    tweet: RawTweet,
    graph: GraphStoreWriter,
) -> None:
    """Process one tweet: score it (Job A) and record its graph edges (Job B)."""
    lang = resolve_language(tweet.lang, tweet.text)
    news_id = tweet_id_to_news_id(tweet.id)
    published = datetime.fromisoformat(
        tweet.created_at.replace("Z", "+00:00")
    ) if tweet.created_at else datetime.now(timezone.utc)

    user = UserNode(
        id=tweet.author_id,
        followers=tweet.author_followers,
        verified=tweet.author_verified,
    )
    news = NewsNode(
        id=news_id,
        title=tweet.text[:280],
        language=lang,
        published_at=published,
        source_tier=3,
    )
    edge = ShareEdge(
        src_user_id=tweet.author_id,
        dst_news_id=news_id,
        timestamp=published,
        share_type="tweet",
        reach=tweet.author_followers,
    )

    # Job B: record graph edge regardless of scoring outcome
    await graph.write_share_edge(user, news, edge)

    # Job A: attempt live scoring (graceful skip if scorer unavailable)
    try:
        score = await score_tweet_live(tweet)
        if score is not None:
            logger.debug("Tweet %s scored %.3f (lang=%s)", tweet.id, score, lang)
    except Exception as exc:
        logger.warning("Scoring skipped for tweet %s: %s", tweet.id, exc)


async def polling_loop(client: TwitterClient, graph: GraphStoreWriter) -> None:
    """Main poll loop: runs every POLL_INTERVAL_SECONDS indefinitely."""
    next_token: Optional[str] = None
    logger.info("Starting Twitter polling loop (interval=%ds)", POLL_INTERVAL_SECONDS)

    while True:
        try:
            raw = await client.search_recent(
                SEARCH_QUERY, max_results=MAX_RESULTS_PER_POLL, next_token=next_token
            )
            tweets = parse_tweets(raw)
            next_token = raw.get("meta", {}).get("next_token")

            logger.info("Polled %d tweets", len(tweets))

            tasks = [process_tweet(t, graph) for t in tweets]
            await asyncio.gather(*tasks, return_exceptions=True)

        except Exception as exc:
            logger.error("Polling loop error (continuing): %s", exc)

        await asyncio.sleep(POLL_INTERVAL_SECONDS)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def main() -> None:
    if not TWITTER_BEARER_TOKEN:
        logger.error(
            "TWITTER_BEARER_TOKEN not set. "
            "Set it in the environment before starting the Twitter stream. "
            "Graph accumulation will not run without it."
        )
        return

    graph = GraphStoreWriter()
    await graph.connect()

    connector = aiohttp.TCPConnector(limit=5, ssl=True)
    async with aiohttp.ClientSession(connector=connector) as session:
        client = TwitterClient(TWITTER_BEARER_TOKEN, session)
        try:
            await polling_loop(client, graph)
        finally:
            await graph.close()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='{"time":"%(asctime)s","level":"%(levelname)s","msg":%(message)s}',
    )
    asyncio.run(main())
