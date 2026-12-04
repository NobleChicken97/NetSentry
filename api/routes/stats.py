"""
Public platform stats — powers the dashboard's System Overview tab.
GET /v1/stats: KB size, source registry composition, fusion weights.
Read-only; gated by the same X-API-Key + rate-limit dependency as the other
/v1 endpoints, since it discloses thresholds and configuration details.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends

from api.middleware.ratelimit import rate_limited_key
from config.settings import (
    FAKE_THRESHOLD,
    REAL_THRESHOLD,
    WEIGHT_CONTENT,
    WEIGHT_CROSS_SOURCE,
    WEIGHT_SOURCE,
    WEIGHT_TEMPORAL,
)
from config.sources import ALL_SOURCES, RSS_SOURCES, TIER0_SOURCES
from rag.knowledge_base import KnowledgeBase

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/stats", tags=["stats"])

_kb = KnowledgeBase()

# Tier 0 has one SourceConfig per (org, language) feed — collapse to distinct orgs.
FACT_CHECKER_ORGS = sorted({s.key.split("_")[0] for s in TIER0_SOURCES})
_ORG_DISPLAY_NAMES = {"altnews": "AltNews", "boom": "BOOM Live", "factly": "Factly", "vishvas": "Vishvas News"}
FACT_CHECKER_ORGS = [_ORG_DISPLAY_NAMES.get(k, k) for k in FACT_CHECKER_ORGS]


@router.get("")
async def stats(key=Depends(rate_limited_key)):
    kb_count = await _kb.count()
    return {
        "kb_fact_check_count": kb_count,
        "fact_checker_orgs": FACT_CHECKER_ORGS,
        "fact_checker_feed_count": len(TIER0_SOURCES),
        "total_registered_sources": len(ALL_SOURCES),
        "total_rss_feeds": len(RSS_SOURCES),
        "fusion_weights": {
            "content": WEIGHT_CONTENT,
            "temporal": WEIGHT_TEMPORAL,
            "source_credibility": WEIGHT_SOURCE,
            "cross_source_disagreement": WEIGHT_CROSS_SOURCE,
        },
        "thresholds": {"fake": FAKE_THRESHOLD, "real": REAL_THRESHOLD},
        "api_version": "v1",
    }
