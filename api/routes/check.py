"""
On-demand claim checking:
  POST /v1/check  {"text": "...", "url": "...", "lang": "hi"}

Runs the full detection pipeline on a user-submitted claim and returns a
PublicVerdict. Language is auto-detected (the optional lang field is a hint),
so a Tamil claim automatically receives its weak-coverage warning.

Debug evaluation overrides:
  heuristic=STRICT_SOURCE   re-fuse with source dominance (0.6 source + 0.4 content)
  heuristic=TEMPORAL_ONLY   use temporal score alone as the final signal
  threshold=<float>         override FAKE_THRESHOLD for label assignment
These three are honored ONLY when debug=true (evaluator what-if views).

Strict mode is a request-level mode, not an evaluator tool:
  strict=true   lower FAKE_THRESHOLD to 0.45 (stricter flagging) for this request
It is honored with or without debug so the live dashboard toggle works.
"""

from __future__ import annotations

import hashlib
import logging
import unicodedata
from datetime import datetime, timezone
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from api.middleware.ratelimit import rate_limited_key
from api.serializers import to_public_dict
from config.settings import COVERAGE_MULTIPLIER, FAKE_THRESHOLD, REAL_THRESHOLD

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["check"])


# Control characters carry no verifiable claim and previously caused a silent
# persistence failure — reject them at the edge (audit M-5). Newlines, carriage
# returns and tabs remain permitted as ordinary whitespace.
_WHITESPACE_CONTROLS = {chr(9), chr(10), chr(13)}

# A claim needs at least this many distinct letters. Degenerate submissions
# ("a" * 5000, a wall of emoji, one Devanagari syllable repeated) collapse to a
# handful of distinct characters; scoring them produced a FAKE verdict citing an
# unrelated fact-check (audit C-1).
_MIN_DISTINCT_LETTERS = 3


def _input_rejection_reason(text: str) -> Optional[str]:
    """Reason string when `text` carries no verifiable claim, else None.

    Such inputs have no semantic content, so every downstream score is noise.
    Rejecting them before scoring guarantees no verdict — and no fact-check
    citation — is ever produced for them.
    """
    if any(
        unicodedata.category(ch) == "Cc" and ch not in _WHITESPACE_CONTROLS
        for ch in text
    ):
        return "Control characters are not allowed in submitted text."
    stripped = text.strip()
    if len({ch for ch in stripped if ch.isalpha()}) < _MIN_DISTINCT_LETTERS:
        return (
            "Text does not contain enough distinct letters to verify a claim "
            "(this looks like degenerate or repetitive input)."
        )
    tokens = stripped.split()
    if len(tokens) >= 5 and len(set(tokens)) / len(tokens) < 0.2:
        return "Text is too repetitive to verify a claim."
    return None


class CheckRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=5000)
    url: Optional[str] = Field(None, max_length=2000)
    lang: Optional[str] = Field(None, max_length=8)


def _apply_debug_overrides(result, heuristic: Optional[str], threshold: Optional[float], strict: bool):
    """Recompute final score / label / confidence for evaluator what-if views
    and strict-mode requests. Mutates the DetectionResult in place so the
    score_breakdown and label reflect the selected override. The production
    fusion weights are untouched.
    """
    from models.detector import DetectionResult

    if not isinstance(result, DetectionResult):
        return result

    if heuristic == "TEMPORAL_ONLY":
        final_score = float(result.temporal_score or 0.0)
    elif heuristic == "STRICT_SOURCE":
        final_score = 0.6 * float(result.source_score or 0.0) + 0.4 * float(result.content_score or 0.0)
    else:
        final_score = float(result.final_score)

    final_score = max(0.0, min(final_score, 1.0))

    fake_threshold = FAKE_THRESHOLD
    if threshold is not None:
        fake_threshold = max(0.0, min(threshold, 1.0))
    elif strict:
        fake_threshold = 0.45   # stricter than the 0.60 production default

    if final_score >= fake_threshold:
        label = "FAKE"
    elif final_score <= REAL_THRESHOLD:
        label = "REAL"
    else:
        label = "UNVERIFIED"

    coverage_mult = COVERAGE_MULTIPLIER.get(getattr(result, "rag_language_coverage", "none"), 0.60)
    raw_confidence = abs(final_score - 0.5) * 2
    confidence = round(raw_confidence * coverage_mult, 3)

    result.final_score = round(final_score, 4)
    result.label = label
    result.confidence = confidence

    overrides = []
    if heuristic:
        overrides.append(f"heuristic={heuristic}")
    if threshold is not None:
        overrides.append(f"threshold={threshold}")
    if strict:
        overrides.append("strict=true")
    result.debug_explanation += f" [DEBUG OVERRIDE: {' '.join(overrides)} → label={label}, score={result.final_score:.2f}]"

    return result


@router.post("/check")
async def check_claim(
    body: CheckRequest,
    debug: bool = Query(False, description="Include score breakdown for evaluation"),
    heuristic: Optional[Literal["DEFAULT_FUSION", "STRICT_SOURCE", "TEMPORAL_ONLY"]] = Query(
        None, description="Evaluator-only fusion override (ignored unless debug=true)"
    ),
    threshold: Optional[float] = Query(
        None, ge=0.0, le=1.0, description="Evaluator-only FAKE threshold override (ignored unless debug=true)"
    ),
    strict: bool = Query(False, description="Request-level stricter flagging: lower FAKE_THRESHOLD to 0.45"),
    key=Depends(rate_limited_key),
):
    """Score a submitted claim and return its public verdict."""
    reason = _input_rejection_reason(body.text)
    if reason:
        raise HTTPException(status_code=422, detail=f"INSUFFICIENT_INPUT: {reason}")

    try:
        from pipeline import process_item
        from sources.fetcher import NewsItem
    except Exception as exc:
        logger.error("Pipeline unavailable: %s", exc)
        raise HTTPException(status_code=503, detail="Detection pipeline unavailable") from exc

    item_id = hashlib.sha256(f"check:{body.text}".encode()).hexdigest()[:16]
    item = NewsItem(
        id=item_id,
        title=body.text[:200],
        content=body.text,
        url=body.url or "",
        source_key="unverified_twitter",
        source_name="User submission",
        source_credibility=0.30,
        source_tier=3,
        published_at=datetime.now(timezone.utc),
        language=body.lang or "en",
    )

    try:
        result = await process_item(item)
    except Exception as exc:
        logger.error("check_claim detection failed: %s", exc)
        raise HTTPException(status_code=503, detail="Detection temporarily unavailable") from exc

    # strict is a request-level mode (works without debug); heuristic/threshold
    # are evaluator what-if tools that require debug=true.
    if strict or (debug and (heuristic or threshold is not None)):
        result = _apply_debug_overrides(result, heuristic, threshold, strict)

    return to_public_dict(
        result,
        item.language,
        debug=debug,
        coverage=item.rag_language_coverage,
        submitted_id=item_id,
        submitted_headline=item.title,
    )
