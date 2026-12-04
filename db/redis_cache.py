"""
Redis cache for hot API responses and rate-limit token buckets.
Gracefully degrades: Redis down → cache misses everywhere (slower but correct)
and rate limiting fails OPEN with a logged warning.

India note: /v1/stories/top is the hottest endpoint during election periods;
its response is cached with a 60s TTL matching the dashboard auto-refresh.
"""

from __future__ import annotations

import contextlib
import json
import logging
import time
from typing import Any, Optional

from config.settings import REDIS_URL

logger = logging.getLogger(__name__)

DEFAULT_TTL_SECONDS = 60


class RedisCache:
    def __init__(self, url: str = REDIS_URL) -> None:
        self._url = url
        self._client: Any = None
        self._available = False

    async def connect(self) -> bool:
        try:
            import redis.asyncio as aioredis
            self._client = aioredis.from_url(self._url, decode_responses=True)
            await self._client.ping()
            self._available = True
            logger.info("RedisCache connected")
        except ImportError:
            logger.warning("redis package not installed; cache disabled")
        except Exception as exc:
            logger.warning("Redis unavailable (%s); cache disabled", exc)
        return self._available

    async def close(self) -> None:
        if self._client is not None:
            with contextlib.suppress(Exception):
                await self._client.aclose()

    @property
    def available(self) -> bool:
        return self._available

    # ------------------------------------------------------------------
    # Generic JSON cache
    # ------------------------------------------------------------------

    async def get_json(self, key: str) -> Optional[Any]:
        if not self._available:
            return None
        try:
            raw = await self._client.get(key)
            return json.loads(raw) if raw else None
        except Exception as exc:
            logger.warning("Redis get failed (%s)", exc)
            return None

    async def set_json(self, key: str, value: Any, ttl: int = DEFAULT_TTL_SECONDS) -> None:
        if not self._available:
            return
        try:
            await self._client.set(key, json.dumps(value, default=str), ex=ttl)
        except Exception as exc:
            logger.warning("Redis set failed (%s)", exc)

    # ------------------------------------------------------------------
    # Token-bucket rate limiting (per API key)
    # ------------------------------------------------------------------

    async def check_rate_limit(
        self, api_key_hash: str, limit_per_minute: int
    ) -> bool:
        """
        Sliding-window counter: allow if requests in the current minute < limit.
        Redis down → fail OPEN (allow) with a warning, never block the platform
        on a cache outage.
        """
        if not self._available:
            logger.warning("Rate limiting degraded: Redis down, failing open")
            return True
        try:
            window = int(time.time() // 60)
            key = f"ratelimit:{api_key_hash}:{window}"
            count = await self._client.incr(key)
            if count == 1:
                await self._client.expire(key, 90)   # window + slack
            return count <= limit_per_minute
        except Exception as exc:
            logger.warning("Rate limit check failed (%s); failing open", exc)
            return True
