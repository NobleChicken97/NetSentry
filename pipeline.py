"""
Main orchestration pipeline.
Ties together fetching → language detection → deduplication → detection →
PostgreSQL persistence. Also runs the awaiting_tier1_confirmation recheck loop.

The pipeline is the only place that calls the detector. All consumption
surfaces (API, dashboard, widget) receive results via the API layer (Phase 4);
they never import from this module or models/ directly.

Graceful degradation: PostgresStore falls back to an in-memory mirror when
Postgres is down; the loop never dies.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional

from config.settings import (
    POLL_INTERVAL_SECONDS,
    RAG_ENABLED,
    SOURCE_GATE_MAX_WAIT_SECONDS,
    SOURCE_GATE_RECHECK_SECONDS,
)
from core.deduplicator import StoryCluster, deduplicate
from db.postgres_store import shared_store
from models.detector import DetectionResult, FakeNewsDetector
from nlp.language_detector import annotate_language
from nlp.contradiction import (
    _MIN_CLAIM_COVERAGE,
    claim_coverage,
    detect_contradiction,
)
from nlp.multilingual_embedder import cosine_similarity, embed_single
from nlp.text_utils import normalize_for_matching
from sources.fetcher import NewsItem, fetch_all_sources

logger = logging.getLogger(__name__)

detector = FakeNewsDetector()
store = shared_store   # single process-wide store, shared with api/main.py

# Cluster membership cache for the recheck loop (cluster_id → items)
_cluster_items: dict[str, list[NewsItem]] = {}
# Cluster centroid cache (cluster_id → representative embedding), used to match
# new /v1/check submissions against already-scored clusters (see process_item).
_cluster_centroids: dict[str, list[float]] = {}

# Lower than the deduplicator's SIMILARITY_THRESHOLD (0.82) by design: that
# threshold is calibrated for full-article-vs-full-article batch dedup, but a
# /v1/check submission is typically a short, title-only claim compared against
# a longer seeded/fetched article. Measured empirically — genuine duplicates
# in that asymmetric shape score ~0.73-0.78, while unrelated stories score
# well under 0.15, so 0.70 keeps a wide margin against false merges.
CHECK_MATCH_SIMILARITY_THRESHOLD = 0.70

# A slightly weaker semantic score is accepted when the claim also shares
# almost all of its content vocabulary with a known story. Explicit negations
# can score 0.62-0.69 against their positive reference (the words are the same,
# one function word changes the meaning); the lexical check is what makes the
# match safe without letting unrelated stories merge.
LEXICAL_FALLBACK_MIN_SIMILARITY = 0.50
LEXICAL_FALLBACK_MIN_COVERAGE = _MIN_CLAIM_COVERAGE

# Above this similarity a near-exact submission can inherit the explicit label
# of the seeded story it matches. Below it, wording-only similarity is not
# enough evidence to propagate a label from an unverified source.
# Any accepted cluster match (same 0.70 threshold used for grouping) may
# inherit an explicit editorial label.  Measured live: near-duplicates of a
# seeded story at 0.70-0.85 similarity were being scored UNVERIFIED even
# though they had merged into that story's cluster.
KNOWN_STORY_LABEL_MIN_SIMILARITY = LEXICAL_FALLBACK_MIN_SIMILARITY


# ---------------------------------------------------------------------------
# Single-item processing (used by POST /v1/check)
# ---------------------------------------------------------------------------

async def _find_matching_cluster(item: NewsItem) -> Optional[str]:
    """Compatibility wrapper: the cluster id, if this submission matches one."""
    cluster_id, _ = await _find_matching_cluster_with_score(item)
    return cluster_id


async def _find_matching_cluster_with_score(
    item: NewsItem, exclude: Optional[set[str]] = None
) -> tuple[Optional[str], float]:
    """
    Check a new submission against already-known clusters using the same
    similarity threshold as batch deduplication. Without this, every /v1/check
    call scores a brand-new single-item cluster: temporal_score and
    cross_source_score are structurally zero (both need ≥2 items), capping
    final_score well below FAKE_THRESHOLD even for an exact match to a known
    Tier-0 debunk, and a paraphrase of an already-scored story can land on a
    different verdict than the original.

    Both query and centroid are normalised for surface form first: measured
    MiniLM cosine for an ALL-CAPS + "!!!" duplicate of a real headline was
    0.61-0.70 against the raw text but 0.92-0.98 after normalisation, which is
    the difference between an evidence-free new cluster and a known story.

    Returns (cluster_id, similarity) so callers can decide how strongly to
    trust the match. `exclude` lets a contaminated cluster (a negation-flipped
    copy left by an earlier submission) be skipped and the search repeated.
    """
    if not RAG_ENABLED or not _cluster_centroids:
        return None, 0.0
    vec = await embed_single(
        normalize_for_matching(f"{item.title} {item.content[:200]}")
    )
    if vec is None:
        return None, 0.0
    excluded = set(exclude or ())
    sims: dict[str, float] = {}
    for cluster_id, centroid in _cluster_centroids.items():
        if cluster_id in excluded:
            continue
        sims[cluster_id] = cosine_similarity(vec, centroid)

    # A user-generated cluster (e.g. a negation submitted earlier in the same
    # session) can score higher than the editorial story it was derived from.
    # Rank acceptable candidates by editorial trust FIRST, then similarity, so
    # later wordings rejoin the labelled story instead of inheriting an
    # unlabelled user cluster's no-evidence verdict.
    candidates: list[tuple[bool, float, float, str]] = []
    for cluster_id, sim in sims.items():
        known = _cluster_items.get(cluster_id, [])
        if not known:
            continue
        ref_item = max(known, key=lambda i: i.source_credibility)
        coverage = claim_coverage(item.content, f"{ref_item.title} {ref_item.content}")
        if coverage < LEXICAL_FALLBACK_MIN_COVERAGE:
            # High cosine but different claims (measured 0.709 between two
            # unrelated Hindi stories): never merge.
            continue
        if sim < LEXICAL_FALLBACK_MIN_SIMILARITY:
            continue
        trusted = any(i.label is not None for i in known)
        candidates.append((trusted, sim, coverage, cluster_id))

    if not candidates:
        return None, max(sims.values(), default=0.0)

    trusted, sim, coverage, cluster_id = max(candidates)
    if not trusted and sim < CHECK_MATCH_SIMILARITY_THRESHOLD:
        logger.debug(
            "Lexical fallback cluster match %s (cos=%.3f, coverage=%.3f)",
            cluster_id, sim, coverage,
        )
    return cluster_id, sim


async def process_item(item: NewsItem) -> DetectionResult:
    """
    Score a NewsItem. Matches against existing clusters first so a paraphrase
    of an already-scored story reuses that cluster's evidence instead of being
    scored in isolation; falls back to a fresh single-item cluster otherwise.
    """
    lang, coverage = annotate_language(item.title + " " + item.content, hint=item.language)
    item.language = lang
    item.rag_language_coverage = coverage

    matched_id, match_sim = await _find_matching_cluster_with_score(item)
    contradiction_flip = False
    contradiction_reference = None
    contradiction_polarity = "FAKE"
    propagated_label = None
    excluded: set[str] = set()

    while matched_id:
        matched_items = _cluster_items.get(matched_id, [])
        if not matched_items:
            excluded.add(matched_id)
            matched_id, match_sim = await _find_matching_cluster_with_score(item, excluded)
            continue
        rep = max(matched_items, key=lambda i: i.source_credibility)
        stored_reference = getattr(rep, "contradiction_reference", None)
        reference_text = f"{rep.title} {rep.content}"
        if stored_reference:
            if detect_contradiction(item.content, stored_reference):
                # Repeat submission of the same negated claim: keep the guard
                # attached to the cluster so the verdict cannot flip back.
                contradiction_flip = True
                contradiction_reference = stored_reference
                contradiction_polarity = getattr(
                    rep, "contradiction_polarity", "FAKE"
                )
                cluster = StoryCluster(
                    cluster_id=matched_id, items=matched_items + [item]
                )
            else:
                # This cluster was created by an EARLIER negation. An
                # affirmative duplicate that merely resembles it must not
                # inherit that flip: drop the contaminated cluster and look
                # for the original verified story instead.
                excluded.add(matched_id)
                matched_id, match_sim = await _find_matching_cluster_with_score(item, excluded)
                continue
            break

        # The full submitted text is the claim. item.title is only a 200-char
        # slice and can cut a word in half ("nominal" -> "no"), manufacturing
        # a negation cue that would flip a true story to FAKE.
        if rep.source_tier <= 1 and detect_contradiction(item.content, reference_text):
            polarity: Optional[str] = None
            if rep.label in ("real", "true", "verified"):
                # A claim that negates a TRUSTED, verified-true story is false.
                polarity = "FAKE"
            elif rep.label in ("fake", "misleading"):
                # A claim that negates a TRUSTED debunk states the corrected
                # fact, so it is true (e.g. "vaccine has no 5G microchip").
                polarity = "REAL"
            if polarity is not None:
                item.contradiction_reference = rep.title  # persists on new cluster
                item.contradiction_polarity = polarity
                contradiction_flip = True
                contradiction_reference = rep.title
                contradiction_polarity = polarity
                cluster = StoryCluster(cluster_id=item.id, items=[item])
                break

        # A near-exact duplicate of a seeded story inherits that story's
        # explicit label. Scorers alone cannot see it: an unverified source
        # contributes at most 0.30 of the fused score, so an obviously fake
        # seeded claim otherwise ends up REAL.
        # Coverage guard: a high cosine alone can link two different stories
        # in the same language (measured 0.709 between the Hindi Gaganyaan seed
        # and an unrelated Hindi "old Kumbh photo" debunk). Requiring that the
        # submitted claim's content words actually appear in the labelled
        # reference (≥60% coverage) blocks that mislabel without losing the
        # near-duplicates this path is meant to fix (ISRO paraphrase 1.00,
        # NASA exact 1.00).
        if (
            match_sim >= KNOWN_STORY_LABEL_MIN_SIMILARITY
            and claim_coverage(item.content, reference_text) >= _MIN_CLAIM_COVERAGE
        ):
            labeled = [
                i for i in matched_items
                if i.label in ("real", "true", "verified", "fake", "misleading")
            ]
            if labeled:
                best_labeled = max(labeled, key=lambda i: i.source_credibility)
                propagated_label = best_labeled.label

        cluster = StoryCluster(cluster_id=matched_id, items=matched_items + [item])
        break
    else:
        cluster = StoryCluster(cluster_id=item.id, items=[item])

    result = await detector.detect(
        cluster,
        contradiction_flip=contradiction_flip,
        contradiction_reference=contradiction_reference,
        contradiction_polarity=contradiction_polarity,
        propagated_label=propagated_label,
    )
    _cluster_items[result.cluster_id] = cluster.items

    if RAG_ENABLED:
        centroid_vec = await embed_single(
            normalize_for_matching(
                f"{cluster.representative.title} {cluster.representative.content[:200]}"
            )
        )
        if centroid_vec is not None:
            _cluster_centroids[result.cluster_id] = centroid_vec

    await store.save_result(result, cluster.items)
    return result


# ---------------------------------------------------------------------------
# Batch processing (called by polling loop)
# ---------------------------------------------------------------------------

async def process_batch(items: list[NewsItem]) -> list[DetectionResult]:
    """Annotate languages → deduplicate → detect each cluster → persist."""
    for item in items:
        lang, coverage = annotate_language(item.title + " " + item.content, hint=item.language)
        item.language = lang
        item.rag_language_coverage = coverage

    clusters = await deduplicate(items)
    logger.info("Processing %d clusters", len(clusters))

    tasks = [detector.detect(cluster) for cluster in clusters]
    raw = await asyncio.gather(*tasks, return_exceptions=True)

    results: list[DetectionResult] = []
    for cluster, r in zip(clusters, raw, strict=False):
        if isinstance(r, DetectionResult):
            _cluster_items[r.cluster_id] = cluster.items
            if RAG_ENABLED:
                centroid_vec = await embed_single(
                    normalize_for_matching(
                        f"{cluster.representative.title} "
                        f"{cluster.representative.content[:200]}"
                    )
                )
                if centroid_vec is not None:
                    _cluster_centroids[r.cluster_id] = centroid_vec
            await store.save_result(r, cluster.items)
            results.append(r)
        else:
            logger.warning("Detection task raised: %s", r)

    return results


# ---------------------------------------------------------------------------
# Read helpers (the API layer calls these via the store)
# ---------------------------------------------------------------------------

async def get_result(cluster_id: str) -> Optional[DetectionResult]:
    return await store.get_result(cluster_id)


async def get_top_n(n: int = 20, language: Optional[str] = None) -> list[DetectionResult]:
    return await store.get_top_n(n, language)


# ---------------------------------------------------------------------------
# Source-gate recheck loop
# ---------------------------------------------------------------------------

async def recheck_pending() -> None:
    """
    Re-evaluate every awaiting_tier1_confirmation story:
      - if a Tier 1 source now covers the story cluster → re-run detection
      - if older than SOURCE_GATE_MAX_WAIT_SECONDS → archive as UNVERIFIED
    """
    now = datetime.now(timezone.utc)
    pending = await store.get_pending_recheck()
    if not pending:
        return

    logger.info("Rechecking %d source-gated stories", len(pending))

    for result, first_scored in pending:
        cluster_id = result.cluster_id
        age_seconds = (now - first_scored).total_seconds()

        if age_seconds > SOURCE_GATE_MAX_WAIT_SECONDS:
            logger.info("Source gate timeout for %s; archiving as UNVERIFIED", cluster_id)
            result.explanation += " [SOURCE GATE: timed out after 2h, archived as UNVERIFIED.]"
            result.awaiting_tier1_confirmation = False
            result.label = "UNVERIFIED"
            await store.save_result(result, _cluster_items.get(cluster_id))
            continue

        # Re-run detection on the cluster — fresh fetches may have added
        # Tier 1 items to the cluster via the regular polling loop
        items = _cluster_items.get(cluster_id)
        if not items:
            continue
        has_tier1 = any(it.source_tier <= 1 for it in items)
        if has_tier1:
            cluster = StoryCluster(cluster_id=cluster_id, items=items)
            try:
                new_result = await detector.detect(cluster)
                await store.save_result(new_result, items)
                logger.info(
                    "Source gate resolved for %s: label=%s", cluster_id, new_result.label
                )
            except Exception as exc:
                logger.warning("Recheck detection failed for %s: %s", cluster_id, exc)


# ---------------------------------------------------------------------------
# Orchestrator entry point
# ---------------------------------------------------------------------------

async def run_pipeline() -> None:
    """
    Main pipeline loop:
    1. Fetch all sources every POLL_INTERVAL_SECONDS.
    2. Re-check source-gate pending stories every SOURCE_GATE_RECHECK_SECONDS.
    The loop never dies — every error is caught and logged.
    """
    logger.info("Pipeline starting")
    await store.connect()

    async def _fetch_and_process() -> None:
        while True:
            try:
                items = await fetch_all_sources()
                await process_batch(items)
            except Exception as exc:
                logger.error("Pipeline fetch/process error (continuing): %s", exc)
            await asyncio.sleep(POLL_INTERVAL_SECONDS)

    async def _recheck_loop() -> None:
        while True:
            try:
                await recheck_pending()
            except Exception as exc:
                logger.error("Recheck loop error (continuing): %s", exc)
            await asyncio.sleep(SOURCE_GATE_RECHECK_SECONDS)

    try:
        await asyncio.gather(_fetch_and_process(), _recheck_loop())
    finally:
        await store.close()


if __name__ == "__main__":
    import logging as _logging
    _logging.basicConfig(level="INFO")
    asyncio.run(run_pipeline())
