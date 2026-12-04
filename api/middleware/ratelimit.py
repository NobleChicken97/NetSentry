"""
Per-key rate limiting using the Redis sliding-window counter in db/redis_cache.py.
Redis down → fail OPEN (allow) — availability over strictness for a public
information service; the outage is logged for ops.
"""

from __future__ import annotations

import logging

from fastapi import Depends, HTTPException

from api.middleware.auth import ApiKeyInfo, require_api_key

logger = logging.getLogger(__name__)

# Set by api/main.py at startup
_cache = None


def set_cache(cache) -> None:
    global _cache
    _cache = cache


async def rate_limited_key(
    key_info: ApiKeyInfo = Depends(require_api_key),
) -> ApiKeyInfo:
    """FastAPI dependency: enforces the per-key rate limit after auth."""
    if _cache is None:
        return key_info   # rate limiting not initialised → fail open
    allowed = await _cache.check_rate_limit(
        key_info.key_hash, key_info.rate_limit_per_minute
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({key_info.rate_limit_per_minute}/min)",
            headers={"Retry-After": "60"},
        )
    return key_info
