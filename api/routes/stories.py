"""
Public story endpoints:
  GET /v1/stories/top?n=20&lang=hi   — ranked fake/unverified stories
  GET /v1/stories/{id}               — single story verdict (public fields only)

All responses pass through the public serializer; internal fields never leak.
Top-N responses are cached in Redis for 60s (dashboard auto-refresh cadence).
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from api.middleware.ratelimit import rate_limited_key
from api.serializers import to_public_dict

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/stories", tags=["stories"])

_store = None
_cache = None


def set_backends(store, cache) -> None:
    global _store, _cache
    _store = store
    _cache = cache


@router.get("/top")
async def top_stories(
    n: int = Query(20, ge=1, le=100),
    lang: Optional[str] = Query(None, max_length=8),
    debug: bool = Query(False, description="Include score breakdown for evaluation"),
    key=Depends(rate_limited_key),
):
    """Top-n stories ranked by fake score, optionally filtered by language."""
    if _store is None:
        raise HTTPException(status_code=503, detail="Service initialising")

    cache_key = f"top:{n}:{lang or 'all'}:{debug}"
    if _cache is not None:
        cached = await _cache.get_json(cache_key)
        if cached is not None:
            return cached

    try:
        results = await _store.get_top_n(n, lang)
    except Exception as exc:
        logger.error("top_stories failed: %s", exc)
        raise HTTPException(status_code=503, detail="Storage temporarily unavailable") from exc

    body = {
        "stories": [to_public_dict(r, debug=debug) for r in results],
        "count": len(results),
        "api_version": "v1",
    }
    if _cache is not None:
        await _cache.set_json(cache_key, body, ttl=60)
    return body


@router.get("/{story_id}")
async def get_story(
    story_id: str,
    debug: bool = Query(False, description="Include score breakdown for evaluation"),
    key=Depends(rate_limited_key),
):
    """Single story verdict by cluster ID."""
    if _store is None:
        raise HTTPException(status_code=503, detail="Service initialising")

    try:
        result = await _store.get_result(story_id)
    except Exception as exc:
        logger.error("get_story failed: %s", exc)
        raise HTTPException(status_code=503, detail="Storage temporarily unavailable") from exc

    if result is None:
        raise HTTPException(status_code=404, detail="Story not found")
    return to_public_dict(result, debug=debug)
