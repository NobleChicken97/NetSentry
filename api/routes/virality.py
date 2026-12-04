"""
Virality research surface — deliberately SEPARATE from the veracity verdict.

  POST /v1/virality             {"events": [...], "window_type": "time", "window_value": 120}
  GET  /v1/virality/benchmark   LOEO benchmark numbers (logistic vs centroid)

Forecasts a public cascade's **virality class** (low/medium/high) from the
logistic-on-handcrafted-features model (overall LOEO mean macro-F1 0.690 vs the
nearest-centroid reference 0.3935). This is NOT a fake/real judgement: labels
are event-relative tertiles, and the production veracity detector is unchanged.

Auth: the same X-API-Key gate as /v1/check (rate-limited).
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from api.middleware.ratelimit import rate_limited_key

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/virality", tags=["virality"])


class CascadeEvent(BaseModel):
    """One post in a cascade. Only timestamp + user_id are required."""

    timestamp: str = Field(..., min_length=1, max_length=64)
    user_id: Optional[str] = Field(None, max_length=64)
    tweet_id: Optional[str] = Field(None, max_length=64)
    kind: Optional[str] = Field(None, max_length=16)
    text: Optional[str] = Field(None, max_length=5000)
    in_reply_to_tweet_id: Optional[str] = Field(None, max_length=64)
    mentions: Optional[list[str]] = None
    user: Optional[dict] = None


class ViralityRequest(BaseModel):
    events: list[CascadeEvent] = Field(..., min_length=1)
    window_type: Optional[str] = Field(None, max_length=16)
    window_value: Optional[int] = Field(None, ge=1, le=100000)


@router.post("")
async def forecast(body: ViralityRequest, key=Depends(rate_limited_key)):
    """Forecast virality class for a submitted cascade (not a truth verdict)."""
    try:
        from ml.temporal.virality import predict_virality
    except Exception as exc:  # pragma: no cover - import guard
        logger.error("Virality module unavailable: %s", exc)
        raise HTTPException(status_code=503, detail="Virality model unavailable") from exc

    events = [event.model_dump(exclude_none=True) for event in body.events]
    kwargs = {}
    if body.window_type:
        kwargs["window_type"] = body.window_type
    if body.window_value:
        kwargs["window_value"] = body.window_value

    try:
        return predict_virality(events, **kwargs)
    except FileNotFoundError as exc:
        logger.error("Virality artifact missing: %s", exc)
        raise HTTPException(status_code=503, detail="Virality model not trained") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/benchmark")
async def benchmark(key=Depends(rate_limited_key)):
    """LOEO benchmark + artifact metadata for the research panel."""
    from ml.temporal.virality import DISCLAIMER, load_benchmark, model_info

    result = load_benchmark()
    result["disclaimer"] = DISCLAIMER
    result["api_version"] = "v1"
    try:
        result["model"] = model_info()
    except FileNotFoundError:
        result["model"] = None
    return result
