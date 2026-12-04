"""
Public serializer: converts internal DetectionResult objects into PublicVerdict,
the only shape external API consumers and the widget ever receive.

Rules enforced here (never bypass):
  - No internal fields: raw embeddings, internal IDs, debug strings,
    source-gate bracket text are stripped.
  - coverage_warning is REQUIRED when rag_language_coverage is partial/weak/none
    — the language-coverage honesty rule made visible to the outside world.
  - sources expose name + tier only, never internal source keys.
  - debug=True adds score_breakdown for evaluator/internal use.
  - tgnn_score/virality_score are deterministic heuristic signals from
    ml/temporal/inference.py (B-1b honesty contract) — NOT the trained TGN.
    Consumers should display them as "Temporal Risk", not "TGNN Score".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Optional

from models.detector import DetectionResult

API_VERSION = "v1"

_DEBUG_BRACKET_RE = re.compile(r"\s*\[SOURCE GATE:[^\]]*\]")

_COVERAGE_WARNINGS = {
    "partial": (
        "Partial fact-checker coverage in this language. Fact-checking exists "
        "but is thinner than for English or Hindi, so treat this verdict as "
        "somewhat less certain."
    ),
    "weak": (
        "Limited fact-checker coverage in this language. "
        "This verdict relies on weaker signals and has reduced confidence."
    ),
    "none": (
        "No fact-checker coverage in this language. "
        "This verdict is based on source credibility and spread patterns only."
    ),
}


@dataclass
class PublicVerdict:
    """What external API consumers and the widget receive. No internal fields."""
    id: str
    headline: str
    label: str
    confidence: float
    language: str
    coverage_warning: Optional[str]
    explanation: str
    sources: list[dict]
    checked_at: str
    fact_check_source: Optional[str] = None
    fact_check_url: Optional[str] = None
    fact_check_title: Optional[str] = None
    api_version: str = API_VERSION
    tgnn_score: Optional[float] = None
    virality_score: Optional[float] = None
    cib_detected: bool = False
    actor_cluster_id: Optional[str] = None
    score_breakdown: Optional[dict] = None
    cluster_id: Optional[str] = None


def to_public(
    result: DetectionResult,
    language: Optional[str] = None,
    debug: bool = False,
    coverage: Optional[str] = None,
    submitted_id: Optional[str] = None,
    submitted_headline: Optional[str] = None,
) -> PublicVerdict:
    """Serialize an internal DetectionResult into the public schema.

    `language`/`coverage` describe the SUBMITTED text and win over the stored
    verdict's own values, which on a cross-request cluster match can belong to a
    different-language anchor item.

    `submitted_id`/`submitted_headline` identify the text the CALLER submitted.
    On a cross-request cluster match, `result.cluster_id`/`result.headline`
    belong to the cluster's anchor item — another caller's submission — so the
    public `id`/`headline` are taken from the submitted text instead, and the
    reused cluster is exposed separately as `cluster_id`. When not supplied the
    stored values are used unchanged (the feed/`/v1/stories` path).
    """
    actual_language = language or getattr(result, "language", None) or "en"
    explanation = _DEBUG_BRACKET_RE.sub("", result.explanation).strip()

    if result.awaiting_tier1_confirmation:
        explanation += (
            " This high-risk story has not yet been confirmed by a major news "
            "outlet; the verdict is withheld pending verification."
        )

    coverage_warning = _COVERAGE_WARNINGS.get(coverage or result.rag_language_coverage)

    # De-duplicate by (name, tier) and cap the list: repeated calls append the
    # caller's own submission to the cluster, which previously bloated this to
    # 65 entries with 56 identical (audit NEW-2).
    sources = []
    seen_sources: set = set()
    for s in result.source_breakdown or []:
        key = (s.get("source", ""), s.get("tier", 3))
        if key in seen_sources:
            continue
        seen_sources.add(key)
        sources.append({"name": key[0], "tier": key[1]})
        if len(sources) >= 10:
            break

    score_breakdown = None
    if debug:
        score_breakdown = {
            "final_score": round(result.final_score, 4),
            "content_score": round(result.content_score, 4),
            "temporal_score": round(result.temporal_score, 4),
            "source_score": round(result.source_score, 4),
            "cross_source_score": round(result.cross_source_score, 4),
            "rag_language_coverage": result.rag_language_coverage,
            "fact_checker_verdict": result.fact_checker_verdict,
            "rag_verdict": result.rag_verdict,
            "rag_confidence": round(result.rag_confidence, 4) if result.rag_confidence is not None else None,
            "debug_explanation": result.debug_explanation,
        }

    return PublicVerdict(
        id=submitted_id or result.cluster_id,
        headline=submitted_headline or result.headline,
        label=result.label,
        confidence=round(result.confidence, 3),
        language=actual_language,
        coverage_warning=coverage_warning,
        explanation=explanation,
        sources=sources,
        checked_at=result.scored_at.isoformat(),
        fact_check_source=result.matched_source,
        fact_check_url=result.matched_url,
        fact_check_title=result.matched_title,
        tgnn_score=round(result.tgnn_score, 3) if result.tgnn_score is not None else None,
        virality_score=round(result.virality_score, 3) if result.virality_score is not None else None,
        cib_detected=result.cib_detected,
        actor_cluster_id=result.actor_cluster_id,
        score_breakdown=score_breakdown,
        cluster_id=result.cluster_id,
    )


def to_public_dict(
    result: DetectionResult,
    language: Optional[str] = None,
    debug: bool = False,
    coverage: Optional[str] = None,
    submitted_id: Optional[str] = None,
    submitted_headline: Optional[str] = None,
) -> dict:
    """PublicVerdict as a JSON-ready dict (FastAPI response body)."""
    d = asdict(
        to_public(result, language, debug, coverage, submitted_id, submitted_headline)
    )
    if not debug:
        d.pop("score_breakdown", None)
    return d
