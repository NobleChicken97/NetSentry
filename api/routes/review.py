"""Review queue: rank stories for human review by uncertainty and coverage.

The public top-stories endpoint ranks by fake score. That is the wrong order for
an analyst: the most useful cases are the uncertain ones, the weak-language
ones, the UNVERIFIED ones, and the stories still waiting for a second source.
This endpoint returns the same public story shape plus ``review_priority`` and
``review_reason``.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query

from api.middleware.ratelimit import rate_limited_key
from api.serializers import to_public_dict

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/review", tags=["review"])

_store = None

_COVERAGE_PENALTY = {
    "weak": 1.0,
    "partial": 0.6,
    "none": 0.3,
    "strong": 0.0,
}


def set_store(store) -> None:
    global _store
    _store = store


def _priority(result) -> tuple[float, str]:
    coverage = getattr(result, "rag_language_coverage", "none") or "none"
    uncertainty = 1.0 - float(getattr(result, "confidence", 0.0) or 0.0)
    coverage_penalty = _COVERAGE_PENALTY.get(coverage, 0.3)
    label_bonus = 0.3 if getattr(result, "label", "") == "UNVERIFIED" else 0.0
    awaiting_bonus = 0.2 if getattr(result, "awaiting_tier1_confirmation", False) else 0.0
    score = uncertainty + coverage_penalty + label_bonus + awaiting_bonus

    reasons: list[str] = []
    if uncertainty >= 0.5:
        reasons.append("low confidence")
    if coverage in {"weak", "partial"}:
        reasons.append(f"{coverage} language coverage")
    if label_bonus:
        reasons.append("UNVERIFIED verdict")
    if awaiting_bonus:
        reasons.append("awaiting second source")
    return round(score, 4), ", ".join(reasons) or "routine review"


@router.get("/queue")
async def review_queue(
    limit: int = Query(20, ge=1, le=100),
    key=Depends(rate_limited_key),
):
    """Stories ranked for analyst review, most useful first."""
    if _store is None:
        raise HTTPException(status_code=503, detail="Service initialising")
    try:
        results = await _store.get_top_n(100)
    except Exception as exc:
        logger.error("review_queue failed: %s", exc)
        raise HTTPException(status_code=503, detail="Storage temporarily unavailable") from exc

    ranked = []
    for result in results:
        priority, reason = _priority(result)
        public = to_public_dict(result)
        public["review_priority"] = priority
        public["review_reason"] = reason
        ranked.append(public)
    ranked.sort(key=lambda item: item["review_priority"], reverse=True)
    return {"stories": ranked[:limit], "count": len(ranked[:limit]), "api_version": "v1"}
