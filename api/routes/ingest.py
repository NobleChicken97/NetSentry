"""Demo live-ingestion surface for the evaluator.

POST /v1/ingest feeds a news item through the SAME `pipeline.process_item` path
as production ingestion, but lets the caller supply the source identity
(`source_key` from the source registry, optional name/tier/credibility/label)
and simulated amplification (`spread_count`). This is what the /evaluator
"live ingestion timeline" demo uses to drip-feed one story from many sources.

The endpoint is master-key gated and rate limited: it is an evaluator/demo
surface, not a public ingestion API.

Honesty contract: the temporal/graph scores shown by this surface come from the
shipped deterministic heuristic in `ml/temporal/inference.py`, NOT from the
trained TGN (which remains research-only). Every response carries that note.
The per-stage trace is derived from the real verdict/score-breakdown fields; it
does not re-run or replace the pipeline.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from api.middleware.ratelimit import rate_limited_key
from api.routes.check import _input_rejection_reason
from api.serializers import to_public_dict
from config.settings import (
    WEIGHT_CONTENT,
    WEIGHT_CROSS_SOURCE,
    WEIGHT_SOURCE,
    WEIGHT_TEMPORAL,
)
from config.sources import SOURCE_REGISTRY
from nlp.multilingual_embedder import cosine_similarity, embed_single
from nlp.text_utils import normalize_for_matching

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/ingest", tags=["ingest"])

HEURISTIC_NOTE = (
    "Temporal/graph scores are deterministic heuristics over real graph "
    "features (rate, cascade size, depth), the shipped production path. The "
    "trained TGN is research-only. The only neural model at ingest is the "
    "frozen MiniLM encoder used for clustering."
)

_REPLAY_NOTE = (
    "Cluster state is in-process. Restart survival is deterministic replay of "
    "the scenario through this same endpoint."
)

_EVENTS: list[dict] = []
_EVENTS_PATH = Path("data") / "ingestion_demo" / "events.jsonl"

# Up to this many simulated amplifiers per item (each becomes a graph event).
_MAX_SPREAD = 50

# Production fusion weights, imported so the displayed arithmetic cannot drift.
_FUSION_WEIGHTS = {
    "content": WEIGHT_CONTENT,
    "temporal": WEIGHT_TEMPORAL,
    "source": WEIGHT_SOURCE,
    "cross": WEIGHT_CROSS_SOURCE,
}


class IngestRequest(BaseModel):
    title: str = Field(..., min_length=10, max_length=300)
    content: str = Field(..., min_length=10, max_length=5000)
    source_key: str = Field("unverified_twitter", min_length=2, max_length=60)
    source_name: Optional[str] = Field(None, min_length=2, max_length=120)
    source_tier: Optional[int] = Field(None, ge=0, le=3)
    source_credibility: Optional[float] = Field(None, ge=0.0, le=1.0)
    label: Optional[Literal["real", "true", "verified", "fake", "misleading"]] = None
    language: Optional[str] = Field(None, max_length=8)
    url: Optional[str] = Field(None, max_length=2000)
    spread_count: int = Field(
        0, ge=0, le=_MAX_SPREAD, description="Simulated amplification events"
    )


class ReplayRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)


# ---------------------------------------------------------------------------
# Shipped demo scenarios (hand-written, clearly fictional demo data)
# ---------------------------------------------------------------------------

SCENARIOS: dict[str, list[dict]] = {
    "rumor_arc": [
        {
            "title": "Rs 500 COVID compensation for all citizens",
            "content": (
                "Viral WhatsApp message claims the government will credit Rs 500 "
                "COVID compensation to every citizen's bank account."
            ),
            "source_key": "unverified_twitter",
            "spread_count": 0,
        },
        {
            "title": "Rs 500 COVID compensation for all citizens",
            "content": (
                "Forwarded message: the government will credit Rs 500 COVID "
                "compensation to every citizen's bank account; share your details."
            ),
            "source_key": "whatsapp_forward",
            "spread_count": 6,
        },
        {
            "title": "Rs 500 COVID compensation for all citizens",
            "content": (
                "Facebook page repeats the claim that the government will credit "
                "Rs 500 COVID compensation to every citizen's bank account."
            ),
            "source_key": "unknown_fb_page",
            "spread_count": 10,
        },
        {
            "title": "Rs 500 COVID compensation for all citizens",
            "content": (
                "Twitter thread amplifies the viral claim that the government will "
                "credit Rs 500 COVID compensation to every citizen's bank account."
            ),
            "source_key": "unverified_twitter",
            "spread_count": 20,
        },
        {
            "title": "Rs 500 COVID compensation for all citizens",
            "content": (
                "Another Facebook page repeats the claim that the government will "
                "credit Rs 500 COVID compensation to every citizen's bank account."
            ),
            "source_key": "unknown_fb_page",
            "spread_count": 28,
        },
        {
            "title": "Fact check: Rs 500 COVID compensation for all citizens is fake",
            "content": (
                "AltNews fact check: the viral claim that the government will "
                "credit Rs 500 COVID compensation to every citizen's bank account "
                "is false; no such scheme exists."
            ),
            "source_key": "altnews_en",
            "label": "fake",
        },
        {
            "title": "Fact check: Rs 500 COVID compensation claim is false",
            "content": (
                "Newschecker fact check: the viral Rs 500 COVID compensation claim "
                "is false; the government has announced no such scheme."
            ),
            "source_key": "newschecker_en",
            "label": "fake",
        },
    ],
    # 20 steps: social claim -> amplification -> regional/trusted corroboration
    # -> three fact-checker confirmations -> two negations -> recovery.
    "bill_arc": [
        {
            "title": "Parliament passes the new data protection bill",
            "content": (
                "A viral post claims Parliament has passed the new data "
                "protection bill today and that it takes effect immediately."
            ),
            "source_key": "unverified_twitter",
            "spread_count": 2,
        },
        {
            "title": "Parliament passes the new data protection bill",
            "content": (
                "Forwarded message: Parliament has passed the new data protection "
                "bill today and it takes effect immediately."
            ),
            "source_key": "whatsapp_forward",
            "spread_count": 4,
        },
        {
            "title": "Parliament passes the new data protection bill",
            "content": (
                "Facebook page shares the claim that Parliament has passed the new "
                "data protection bill today and it takes effect immediately."
            ),
            "source_key": "unknown_fb_page",
            "spread_count": 6,
        },
        {
            "title": "Parliament passes the new data protection bill",
            "content": (
                "Twitter thread repeats that Parliament has passed the new data "
                "protection bill today and it takes effect immediately."
            ),
            "source_key": "unverified_twitter",
            "spread_count": 8,
        },
        {
            "title": "Parliament passes the new data protection bill",
            "content": (
                "Thinanthi reports Parliament has passed the new data protection "
                "bill today and it will take effect immediately."
            ),
            "source_key": "thinanthi",
        },
        # Trusted corroboration: wording is chosen so each item merges into the
        # same cluster (claim coverage measured against the representative).
        {
            "title": "Parliament passes the new data protection bill",
            "content": (
                "Parliament has passed the new data protection bill today; it "
                "will take effect immediately, The Hindu reports."
            ),
            "source_key": "the_hindu",
            "label": "real",
        },
        {
            "title": "Parliament passes the new data protection bill",
            "content": (
                "PTI confirms Parliament has passed the new data protection bill "
                "today and it will take effect immediately."
            ),
            "source_key": "pti",
            "label": "real",
        },
        {
            "title": "Parliament passes the new data protection bill",
            "content": (
                "NDTV reports Parliament has passed the new data protection bill "
                "today and it will take effect immediately."
            ),
            "source_key": "ndtv",
            "label": "real",
        },
        {
            "title": "Parliament passes the new data protection bill",
            "content": (
                "Indian Express confirms Parliament has passed the new data "
                "protection bill today and it will take effect immediately."
            ),
            "source_key": "indian_express",
            "label": "real",
        },
        {
            "title": "Parliament passes the new data protection bill",
            "content": (
                "PIB Fact Check: Parliament has passed the new data protection "
                "bill today and it will take effect immediately."
            ),
            "source_key": "pib_factcheck",
            "label": "real",
        },
        {
            "title": "Parliament passes the new data protection bill",
            "content": (
                "AltNews fact check: Parliament has passed the new data protection "
                "bill today and it will take effect immediately."
            ),
            "source_key": "altnews_en",
            "label": "real",
        },
        {
            "title": "Parliament passes the new data protection bill",
            "content": (
                "BOOM fact check: Parliament has passed the new data protection "
                "bill today and it will take effect immediately."
            ),
            "source_key": "boom_en",
            "label": "real",
        },
        {
            "title": "Parliament passes the new data protection bill",
            "content": (
                "Factly fact check: Parliament has passed the new data protection "
                "bill today and it will take effect immediately."
            ),
            "source_key": "factly_en",
            "label": "real",
        },
        {
            "title": "Parliament does not pass the new data protection bill",
            "content": (
                "Parliament does not pass the new data protection bill today and "
                "it will take effect immediately."
            ),
            "source_key": "unverified_twitter",
        },
        {
            "title": "Parliament has not passed the new data protection bill",
            "content": (
                "Parliament has not passed the new data protection bill today and "
                "it will take effect immediately."
            ),
            "source_key": "whatsapp_forward",
        },
        # Recovery: an affirmative duplicate must leave the negation cluster and
        # rejoin the verified story.
        {
            "title": "Parliament passes the new data protection bill",
            "content": (
                "The Hindu confirms Parliament has passed the new data protection "
                "bill today; it will take effect immediately."
            ),
            "source_key": "the_hindu",
            "label": "real",
        },
        {
            "title": "Parliament passes the new data protection bill",
            "content": (
                "ANI confirms Parliament has passed the new data protection bill "
                "today; it will take effect immediately."
            ),
            "source_key": "ani",
            "label": "real",
        },
        {
            "title": "Parliament passes the new data protection bill",
            "content": (
                "AltNews fact check update: Parliament has passed the new data "
                "protection bill today and it will take effect immediately."
            ),
            "source_key": "altnews_en",
            "label": "real",
        },
        {
            "title": "Parliament passes the new data protection bill",
            "content": (
                "PIB Fact Check update: Parliament has passed the new data "
                "protection bill today and it will take effect immediately."
            ),
            "source_key": "pib_factcheck",
            "label": "real",
        },
        {
            "title": "Parliament passes the new data protection bill",
            "content": (
                "The Hindu final update: Parliament has passed the new data "
                "protection bill today; it will take effect immediately."
            ),
            "source_key": "the_hindu",
            "label": "real",
        },
    ],
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_source(body: IngestRequest):
    src = SOURCE_REGISTRY.get(body.source_key)
    if src is None:
        raise HTTPException(
            status_code=422,
            detail=(
                f"UNKNOWN_SOURCE_KEY: '{body.source_key}' is not in the source "
                "registry. Use GET /v1/ingest/sources for valid keys."
            ),
        )
    return src


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _normalized_components(features: dict[str, float]) -> dict[str, float]:
    """Mirror the shipped heuristic's normalisation (ml/temporal/inference.py).

    Kept local so the demo can display the live arithmetic; the test suite
    asserts the resulting scores equal `infer_temporal_graph` output.
    """
    cascade = float(features.get("cascade_size", 0.0))
    depth = float(features.get("depth", 0.0))
    span = max(float(features.get("span_seconds", 0.0)), 1.0)
    reply_edges = float(features.get("edge_reply", 0.0))
    spread_rate = (cascade + reply_edges) / (span / 3600.0)
    return {
        "spread_rate": spread_rate,
        "rate": _clamp(spread_rate / 500.0),
        "cascade": _clamp(cascade / 200.0),
        "depth": _clamp(depth / 8.0),
    }


def _record_event(event: dict) -> None:
    _EVENTS.append(event)
    try:
        _EVENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _EVENTS_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
    except OSError as exc:  # audit log is best-effort; never break ingest
        logger.warning("ingestion demo audit log unavailable: %s", exc)


def _graph_snapshot(cluster_id: Optional[str]) -> dict:
    """Temporal graph + features for one cluster (read-only)."""
    try:
        import pipeline as pipeline_module
        from core.deduplicator import StoryCluster
        from ml.adapters import cluster_to_temporal_graph
        from ml.data.features import extract_graph_features

        items = pipeline_module._cluster_items.get(cluster_id or "", [])
        if not items:
            return {
                "cluster_id": cluster_id,
                "nodes": [],
                "edges": [],
                "features": {},
                "normalized": {},
                "scores": {},
                "note": "No in-process cluster for this id yet.",
                "heuristic_note": HEURISTIC_NOTE,
            }
        graph = cluster_to_temporal_graph(
            StoryCluster(cluster_id=cluster_id or "", items=items)
        )
        features = extract_graph_features(graph)
        normalized = _normalized_components(features)
        return {
            "cluster_id": cluster_id,
            "nodes": graph.get("nodes", []),
            "edges": graph.get("edges", []),
            "features": features,
            "normalized": normalized,
            "scores": {
                "tgnn_score": round(
                    _clamp(
                        0.35 * normalized["rate"]
                        + 0.40 * normalized["cascade"]
                        + 0.25 * normalized["depth"]
                    ),
                    4,
                ),
                "virality_score": round(
                    _clamp(
                        0.45 * normalized["rate"]
                        + 0.35 * normalized["cascade"]
                        + 0.20 * normalized["depth"]
                    ),
                    4,
                ),
            },
            "formula": {
                "tgnn_score": "0.35*rate + 0.40*cascade + 0.25*depth",
                "virality_score": "0.45*rate + 0.35*cascade + 0.20*depth",
            },
            "heuristic_note": HEURISTIC_NOTE,
        }
    except Exception as exc:  # pragma: no cover - defensive
        # Best-effort: a successfully ingested item must not lose its event
        # because the display-only snapshot failed.
        logger.warning("graph snapshot failed: %s", exc)
        return {
            "cluster_id": cluster_id,
            "nodes": [],
            "edges": [],
            "features": {},
            "normalized": {},
            "scores": {},
            "note": "Graph snapshot unavailable for this step.",
            "heuristic_note": HEURISTIC_NOTE,
        }


def _items_snapshot(cluster_id: Optional[str]) -> list[dict]:
    try:
        import pipeline as pipeline_module

        items = pipeline_module._cluster_items.get(cluster_id or "", [])
        return [
            {
                "id": it.id,
                "title": it.title,
                "source_name": it.source_name,
                "source_key": it.source_key,
                "source_tier": it.source_tier,
                "source_credibility": round(it.source_credibility, 3),
                "label": it.label,
                "published_at": it.published_at.isoformat(),
                "spread_count": it.spread_count,
            }
            for it in items
        ]
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("items snapshot failed: %s", exc)
        return []


async def _actors_snapshot(cluster_id: Optional[str]) -> dict:
    try:
        import pipeline as pipeline_module
        from actors.detector import detect_actors

        items = pipeline_module._cluster_items.get(cluster_id or "", [])
        clusters = await detect_actors(items) if items else []
        for cluster in clusters:
            cluster["members"] = cluster.get("members", [])[:20]
            cluster.pop("edges", None)
        return {
            "cib_detected": bool(clusters),
            "clusters": clusters[:3],
            "top": clusters[0] if clusters else None,
        }
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("actors snapshot failed: %s", exc)
        return {"cib_detected": False, "clusters": [], "top": None}


def _pipeline_stages(
    body: IngestRequest,
    name: str,
    tier: int,
    credibility: float,
    public: dict,
    joined: bool,
    match_sim: float,
) -> tuple[list[dict], list[str]]:
    """Derive the stage-by-stage trace from the real verdict fields."""
    breakdown = public.get("score_breakdown") or {}
    debug = breakdown.get("debug_explanation") or ""
    content = float(breakdown.get("content_score") or 0.0)
    temporal = float(breakdown.get("temporal_score") or 0.0)
    source = float(breakdown.get("source_score") or 0.0)
    cross = float(breakdown.get("cross_source_score") or 0.0)
    final = float(breakdown.get("final_score") or 0.0)
    weighted = (
        _FUSION_WEIGHTS["content"] * content
        + _FUSION_WEIGHTS["temporal"] * temporal
        + _FUSION_WEIGHTS["source"] * source
        + _FUSION_WEIGHTS["cross"] * cross
    )

    gates: list[str] = []
    if "No-evidence gate applied" in debug:
        gates.append("NO_EVIDENCE")
    if "Query-time contradiction guard" in debug:
        gates.append("CONTRADICTION_GUARD")
    if "Floor applied" in debug:
        gates.append("TIER0_CEILING" if final <= 0.25 else "TIER0_FLOOR")
    if "Known-story label applied" in debug:
        gates.append("LABEL_PROPAGATION")
    if "Tier 0 verdict" in debug:
        gates.append("TIER0_VERDICT")

    overrides: list[str] = []
    if breakdown.get("fact_checker_verdict"):
        overrides.append(f"tier0={breakdown['fact_checker_verdict']}")
    if breakdown.get("rag_verdict"):
        overrides.append(
            f"rag={breakdown['rag_verdict']}@{breakdown.get('rag_confidence')}"
        )
    if "Floor applied" in debug:
        overrides.append("ceiling 0.25" if final <= 0.25 else "floor 0.85")
    if "Known-story label applied" in debug:
        overrides.append("known-label propagation")
    if "Query-time contradiction guard" in debug:
        overrides.append("contradiction flip")

    stages = [
        {
            "id": "INGEST",
            "label": "ITEM INGEST",
            "status": "passed",
            "detail": f"{name} · tier {tier} · credibility {credibility:.2f}",
        },
        {
            "id": "LANGUAGE",
            "label": "LANGUAGE",
            "status": "passed",
            "detail": (
                f"{public.get('language', '—')} · coverage "
                f"{breakdown.get('rag_language_coverage', 'none')}"
            ),
        },
        {
            "id": "EMBED",
            "label": "MINILM EMBED MATCH",
            "status": "passed",
            "detail": (
                f"cosine {match_sim:.3f} vs "
                + ("cluster centroid" if joined else "nearest cluster")
                + " · "
                + (
                    "joined existing cluster"
                    if joined
                    else "split by contradiction guard"
                    if "CONTRADICTION_GUARD" in gates
                    else "new cluster"
                )
            ),
        },
        {
            "id": "CLUSTER",
            "label": "CLUSTER STATE",
            "status": "passed",
            "detail": (
                f"{len(public.get('sources', []))} source(s) · cluster "
                f"{public.get('cluster_id', '—')}"
            ),
        },
        {
            "id": "SCORERS",
            "label": "4 SCORERS",
            "status": "passed",
            "detail": (
                f"content {content:.3f} · temporal {temporal:.3f} · "
                f"source {source:.3f} · cross {cross:.3f}"
            ),
        },
        {
            "id": "FUSION",
            "label": "WEIGHTED FUSION",
            "status": "passed",
            "detail": (
                f"0.35*{content:.3f} + 0.20*{temporal:.3f} + 0.30*{source:.3f} "
                f"+ 0.15*{cross:.3f} = {weighted:.3f} → final {final:.3f} "
                f"(Δ {final - weighted:+.3f})"
            ),
        },
        {
            "id": "OVERRIDES",
            "label": "OVERRIDES / GATES",
            "status": "fired" if (overrides or gates) else "passed",
            "detail": " · ".join(overrides + [f"gate:{g}" for g in gates])
            or "none fired",
        },
        {
            "id": "VERDICT",
            "label": "VERDICT",
            "status": "fired",
            "detail": (
                f"{public.get('label', '—')} · confidence "
                f"{float(public.get('confidence') or 0.0):.3f} · final {final:.3f}"
            ),
        },
    ]
    return stages, gates


async def _run_ingest(body: IngestRequest) -> dict:
    """Construct a NewsItem exactly like the seeder and run the real pipeline."""
    reason = _input_rejection_reason(body.content)
    if reason:
        raise HTTPException(status_code=422, detail=f"INSUFFICIENT_INPUT: {reason}")

    src = _resolve_source(body)
    try:
        import pipeline as pipeline_module
        from sources.fetcher import NewsItem
    except Exception as exc:  # pragma: no cover - defensive
        logger.error("Pipeline unavailable: %s", exc)
        raise HTTPException(status_code=503, detail="Detection pipeline unavailable") from exc

    name = body.source_name or src.name
    tier = body.source_tier if body.source_tier is not None else src.tier
    credibility = (
        body.source_credibility
        if body.source_credibility is not None
        else src.credibility
    )
    now = datetime.now(timezone.utc)
    # Content is part of the id: two events from the same source with the same
    # title but different content must not collide, otherwise a non-matching
    # event reuses the first item's id and overwrites its cluster.
    item_id = hashlib.sha256(
        f"ingest:{body.title}:{body.source_key}:{name}:{body.content}".encode("utf-8")
    ).hexdigest()[:16]
    # Per-source host: two different outlets covering one story must not look
    # coordinated merely because they share a demo domain. Amplifiers of the
    # SAME item still share its URL and therefore still cluster (by design).
    item = NewsItem(
        id=item_id,
        title=body.title,
        content=body.content,
        url=body.url or f"https://{body.source_key}.demo.example.com/{item_id}",
        source_key=body.source_key,
        source_name=name,
        source_credibility=credibility,
        source_tier=tier,
        published_at=now,
        language=body.language or "en",
        label=body.label,
        spread_count=body.spread_count,
        spread_timestamps=[
            now + timedelta(seconds=(idx + 1) * 10)
            for idx in range(body.spread_count)
        ],
    )

    try:
        result = await pipeline_module.process_item(item)
    except Exception as exc:
        logger.error("ingest detection failed: %s", exc)
        raise HTTPException(status_code=503, detail="Detection temporarily unavailable") from exc

    public = to_public_dict(
        result,
        item.language,
        debug=True,
        coverage=item.rag_language_coverage,
        submitted_id=item.id,
        submitted_headline=item.title,
    )

    graph = _graph_snapshot(result.cluster_id)
    items = _items_snapshot(result.cluster_id)
    actors = await _actors_snapshot(result.cluster_id)

    # The displayed match is measured against the cluster that actually
    # received the item (a pre-match can be overridden by the guard re-search).
    # For a new cluster, show the nearest existing cluster instead of 0.000.
    joined = len(items) > 1
    match_sim = 0.0
    centroids = pipeline_module._cluster_centroids
    if centroids:
        vec = await embed_single(
            normalize_for_matching(f"{item.title} {item.content[:200]}")
        )
        if vec is not None:
            if joined:
                centroid = centroids.get(result.cluster_id)
                if centroid is not None:
                    match_sim = cosine_similarity(vec, centroid)
            else:
                nearest = [
                    cosine_similarity(vec, centroid)
                    for cluster_id, centroid in centroids.items()
                    if cluster_id != result.cluster_id and centroid
                ]
                match_sim = max(nearest, default=0.0)

    stages, gates = _pipeline_stages(
        body, name, tier, credibility, public, joined, match_sim
    )

    event = {
        "step": len(_EVENTS) + 1,
        "ingested_at": now.isoformat(),
        "source_name": name,
        "source_key": body.source_key,
        "source_tier": tier,
        "source_credibility": round(credibility, 3),
        "label": public["label"],
        "confidence": public["confidence"],
        "cluster_id": public["cluster_id"],
        "matched_existing_cluster": result.cluster_id if joined else None,
        "joined_cluster": joined,
        "match_similarity": round(match_sim, 4),
        "final_score": public["score_breakdown"]["final_score"],
        "source_score": public["score_breakdown"]["source_score"],
        "cross_source_score": public["score_breakdown"]["cross_source_score"],
        "temporal_score": public["score_breakdown"]["temporal_score"],
        "tgnn_score": public["tgnn_score"],
        "virality_score": public["virality_score"],
        "cib_detected": public["cib_detected"],
        "actor_cluster_id": public["actor_cluster_id"],
        "spread_count": body.spread_count,
        "node_count": graph.get("features", {}).get("node_count"),
        "edge_count": len(graph.get("edges", [])),
        "cascade_size": graph.get("features", {}).get("cascade_size"),
        "depth": graph.get("features", {}).get("depth"),
        "span_seconds": graph.get("features", {}).get("span_seconds"),
        "gates": gates,
        "stages": stages,
        "actor_cluster_size": (
            actors["top"]["size"] if actors.get("top") else 0
        ),
        "heuristic_note": HEURISTIC_NOTE,
        "replay_note": _REPLAY_NOTE,
    }
    _record_event(event)
    return {
        "event": event,
        "verdict": public,
        "graph": graph,
        "items": items,
        "actors": actors,
        "stages": stages,
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("")
async def ingest_item(body: IngestRequest, key=Depends(rate_limited_key)):
    """Feed one item through the production pipeline (master key required)."""
    return await _run_ingest(body)


@router.get("/timeline")
async def get_timeline(key=Depends(rate_limited_key)):
    """Recorded demo ingestion events with per-step snapshots."""
    return {
        "count": len(_EVENTS),
        "events": list(_EVENTS),
        "heuristic_note": HEURISTIC_NOTE,
        "replay_note": _REPLAY_NOTE,
    }


@router.post("/reset")
async def reset_timeline(key=Depends(rate_limited_key)):
    """Clear the in-memory demo timeline (clusters are unaffected)."""
    cleared = len(_EVENTS)
    _EVENTS.clear()
    return {"cleared": cleared, "note": "In-process clusters are unchanged."}


@router.get("/scenario")
async def get_scenarios(key=Depends(rate_limited_key)):
    """The shipped demo scenarios, in order."""
    return {
        "scenarios": SCENARIOS,
        "heuristic_note": HEURISTIC_NOTE,
        "replay_note": _REPLAY_NOTE,
    }


@router.post("/replay")
async def replay_scenario(body: ReplayRequest, key=Depends(rate_limited_key)):
    """Re-ingest a shipped scenario in order (deterministic replay)."""
    events = SCENARIOS.get(body.name)
    if events is None:
        raise HTTPException(status_code=404, detail=f"Unknown scenario '{body.name}'.")
    results = []
    for event in events:
        results.append(await _run_ingest(IngestRequest(**event)))
    return {"scenario": body.name, "steps": results}


@router.get("/graph")
async def get_graph(
    cluster_id: Optional[str] = Query(None, description="Defaults to the last event's cluster"),
    key=Depends(rate_limited_key),
):
    """Temporal graph, feature vector and live score arithmetic for one cluster."""
    target = cluster_id or (_EVENTS[-1]["cluster_id"] if _EVENTS else None)
    return _graph_snapshot(target)


@router.get("/state")
async def get_state(
    cluster_id: Optional[str] = Query(None, description="Defaults to the last event's cluster"),
    key=Depends(rate_limited_key),
):
    """Everything the demo shows for one cluster: items, actors, graph."""
    target = cluster_id or (_EVENTS[-1]["cluster_id"] if _EVENTS else None)
    return {
        "cluster_id": target,
        "items": _items_snapshot(target),
        "actors": await _actors_snapshot(target),
        "graph": _graph_snapshot(target),
        "heuristic_note": HEURISTIC_NOTE,
    }


@router.get("/sources")
async def get_sources(key=Depends(rate_limited_key)):
    """Valid source_key values for POST /v1/ingest."""
    return {
        "sources": [
            {
                "key": cfg.key,
                "name": cfg.name,
                "tier": cfg.tier,
                "credibility": cfg.credibility,
            }
            for cfg in SOURCE_REGISTRY.values()
        ]
    }
