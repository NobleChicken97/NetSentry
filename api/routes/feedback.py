"""
Analyst feedback API — the first slice of the review/calibration loop.

POST /v1/feedback records one analyst decision on a machine verdict.
GET  /v1/feedback/stats returns counts for the review dashboard.

Both endpoints are gated by the same X-API-Key + rate-limit dependency as
/v1/check. The feedback row is deliberately small: the machine label, the
analyst label, self-rated confidence, which evidence cards were opened, the
time taken, and an optional comment. That is enough to measure agreement,
time-to-verdict, and calibration without collecting personal data.
"""

from __future__ import annotations

import json
import logging
from typing import Literal, Optional

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from api.middleware.ratelimit import rate_limited_key
from db.postgres_store import shared_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/feedback", tags=["feedback"])


class FeedbackRequest(BaseModel):
    claim_id: str = Field(..., min_length=1, max_length=64)
    headline: Optional[str] = Field(None, max_length=500)
    machine_label: Literal["FAKE", "REAL", "UNVERIFIED"]
    analyst_label: Literal["FAKE", "REAL", "UNVERIFIED", "NEEDS_MORE_EVIDENCE"]
    confidence: Optional[int] = Field(
        None, ge=1, le=5, description="Analyst self-rated confidence, 1 (low) to 5 (high)"
    )
    language: Optional[str] = Field(None, max_length=8)
    evidence_opened: list[str] = Field(
        default_factory=list, max_length=50, description="Evidence-card ids opened during review"
    )
    seconds: Optional[int] = Field(None, ge=0, le=3600)
    comment: Optional[str] = Field(None, max_length=2000)
    analyst_id: Optional[str] = Field(None, max_length=64)


@router.post("")
async def submit_feedback(body: FeedbackRequest, key=Depends(rate_limited_key)):
    """Record one analyst decision. Returns the stored row id (0 in degraded mode)."""
    payload = body.model_dump()
    payload["evidence_opened"] = json.dumps(payload["evidence_opened"])
    row_id = await shared_store.save_feedback(payload)
    return {"status": "recorded", "id": row_id, "api_version": "v1"}


@router.get("/stats")
async def feedback_stats(key=Depends(rate_limited_key)):
    """Aggregate counts for the analyst review dashboard."""
    data = await shared_store.feedback_stats()
    data["api_version"] = "v1"
    return data


@router.get("/export")
async def export_feedback(
    limit: int = Query(1000, ge=1, le=10000),
    key=Depends(rate_limited_key),
):
    """Recent feedback rows, newest first, for calibration and HITL analysis."""
    rows = await shared_store.get_feedback(limit)
    return {"rows": rows, "count": len(rows), "api_version": "v1"}
