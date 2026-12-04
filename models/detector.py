"""
Core fake news detector.
Fuses four independent signals into a final score, applies hard overrides for
Tier 0 fact-checker verdicts, and enforces the source gate for high-risk topics.

Score formula (weights frozen — do not change without user approval):
  fake_score = 0.35 × content_score
             + 0.20 × temporal_score
             + 0.30 × source_untrustworthiness
             + 0.15 × cross_source_disagreement

Hard overrides:
  Tier 0 FAKE → final = max(final, 0.85)
  Tier 0 REAL → final = min(final, 0.25)

Source gate (after overrides):
  final ≥ FAKE_THRESHOLD AND high-risk AND no Tier 1 source → UNVERIFIED

Coverage multiplier on confidence:
  strong 1.00 | partial 0.90 | weak 0.75 | none 0.60

India note: The source gate generalises the "celebrity death" problem to every
high-risk topic (electoral, communal, security, health, financial, disaster).
Any breaking high-stakes event spreads identically to coordinated fake news.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from config.settings import (
    COVERAGE_MULTIPLIER,
    FAKE_THRESHOLD,
    HIGH_RISK_TOPICS_FLAT,
    RAG_FAKE_FLOOR,
    RAG_FLOOR_MIN_CONFIDENCE,
    RAG_REAL_CEILING,
    REAL_THRESHOLD,
    TIER0_FAKE_FLOOR,
    TIER0_REAL_CEILING,
    WEIGHT_CONTENT,
    WEIGHT_CROSS_SOURCE,
    WEIGHT_SOURCE,
    WEIGHT_TEMPORAL,
)
from config.sources import is_tier0_override_eligible
from core.deduplicator import StoryCluster
from sources.fetcher import NewsItem

logger = logging.getLogger(__name__)

# Explicit label of a near-exact already-seeded story, when no fact-checker
# verdict is available. Deliberately weaker than the Tier 0 floor/ceiling:
# the source that supplied the label is not necessarily a fact-checker.
KNOWN_STORY_FAKE_FLOOR = 0.65
KNOWN_STORY_REAL_CEILING = 0.30


# ---------------------------------------------------------------------------
# DetectionResult — the core output contract (frozen schema; see system spec)
# ---------------------------------------------------------------------------

@dataclass
class DetectionResult:
    cluster_id: str
    headline: str
    content_score: float
    temporal_score: float
    source_score: float
    cross_source_score: float
    final_score: float
    label: str                                # FAKE|REAL|UNVERIFIED
    confidence: float
    explanation: str
    source_breakdown: list[dict]
    language: str = "en"
    rag_language_coverage: str = "none"
    awaiting_tier1_confirmation: bool = False
    fact_checker_verdict: Optional[str] = None
    floor_applied: bool = False
    rag_verdict: Optional[str] = None
    rag_confidence: Optional[float] = None
    matched_source: Optional[str] = None
    matched_url: Optional[str] = None
    matched_title: Optional[str] = None
    tgnn_score: Optional[float] = None
    virality_score: Optional[float] = None
    cib_detected: bool = False
    actor_cluster_id: Optional[str] = None
    debug_explanation: str = ""
    scored_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    topic_tags: list[str] = field(default_factory=list)
    contradiction_flip: bool = False   # provenance: verdict came from the query-time guard


# ---------------------------------------------------------------------------
# Sub-scorers
# ---------------------------------------------------------------------------

class ContentScorer:
    """
    Scores based on content semantics.
    Primary signal: RAG verdict from the fact-checker knowledge base.
    Fallback: caps/exclamation heuristic when RAG has no signal
    (Qdrant down, no match above similarity floor, or sparse weak-language KB).
    """

    def __init__(self) -> None:
        self._rag: Any = None   # lazily constructed so tests can run without qdrant-client
        self._classifier: Any = None

    def _get_rag(self) -> Any | None:
        if self._rag is None:
            try:
                from rag.rag_scorer import RAGScorer
                self._rag = RAGScorer()
            except Exception as exc:
                logger.warning("RAGScorer unavailable (%s); heuristic only", exc)
                self._rag = False   # sentinel: tried and failed, don't retry every call
        return self._rag or None

    def _get_classifier(self) -> Any | None:
        if self._classifier is None:
            try:
                from models.content_classifier import ContentClassifier
                self._classifier = ContentClassifier()
            except Exception as exc:
                logger.warning("ContentClassifier unavailable (%s); heuristic only", exc)
                self._classifier = False
        return self._classifier or None

    async def score(
        self, cluster: StoryCluster
    ) -> tuple[float, Optional[str], Optional[float], Optional[str], Optional[str], Optional[str]]:
        """
        Returns (content_score, rag_verdict, rag_confidence, matched_source, matched_url, matched_title).
        rag_verdict/rag_confidence/matched_source/matched_url/matched_title are
        None when RAG produced no signal.
        """
        rep = cluster.representative
        text = rep.title + " " + rep.content

        # --- RAG lookup (primary content signal) ---
        rag = self._get_rag()
        if rag is not None:
            try:
                rag_result = await rag.score(rep.title, rep.content)
                if rag_result is not None:
                    return (
                        rag_result.fake_score,
                        rag_result.verdict,
                        rag_result.confidence,
                        rag_result.matched_source,
                        rag_result.matched_url,
                        rag_result.matched_title,
                    )
            except Exception as exc:
                logger.warning("RAG scoring failed (%s); using heuristic", exc)

        # Tier 0 fact-checker content in the cluster → hard signal
        tier0_items = [
            it for it in cluster.items
            if it.source_tier == 0
        ]
        if tier0_items:
            # Use lowest source credibility among Tier 0 (worst-case for fake signal)
            avg_cred = sum(it.source_credibility for it in tier0_items) / len(tier0_items)
            fake_sig = 1.0 - avg_cred    # high credibility → low fake signal
            return fake_sig, None, None, None, None, None

        classifier = self._get_classifier()
        if classifier is not None:
            try:
                classifier_score = classifier.score(text)
                if classifier_score is not None:
                    score = max(0.0, min(float(classifier_score), 1.0))
                    return score, None, None, None, None, None
            except Exception as exc:
                logger.warning("ContentClassifier scoring failed (%s); using heuristic", exc)

        # Heuristic: excessive caps, exclamation marks, all-caps words
        caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
        exclamation_count = text.count("!") + text.count("?")
        score = min(caps_ratio * 2 + exclamation_count * 0.05, 1.0)
        return score, None, None, None, None, None


class TemporalScorer:
    """
    Scores based on propagation speed (burst pattern).
    Phase 5 (graph infrastructure) wires in the TGNN score.
    Phase 1 heuristic: burst ratio from spread_count and spread_timestamps.
    """

    def __init__(self) -> None:
        self._inference: Any = None

    def _get_inference(self) -> Any | None:
        if self._inference is None:
            try:
                from ml.temporal.inference import TemporalInference
                self._inference = TemporalInference()
            except Exception as exc:
                logger.warning("TemporalInference unavailable (%s); using heuristic temporal scorer", exc)
                self._inference = False
        return self._inference or None

    async def score_with_signals(self, cluster: StoryCluster) -> tuple[float, Optional[float], Optional[float]]:
        """Returns (temporal_score, tgnn_score, virality_score)."""
        inference = self._get_inference()
        if inference is not None:
            try:
                signals = await inference.score_cluster(cluster)
                return signals.temporal_score, signals.tgnn_score, signals.virality_score
            except Exception as exc:
                logger.warning("TemporalInference failed (%s); using heuristic temporal scorer", exc)

        total_spread = sum(it.spread_count for it in cluster.items)
        if total_spread == 0:
            return 0.0, None, None

        # Collect all spread timestamps across the cluster
        all_ts: list[datetime] = []
        for it in cluster.items:
            all_ts.extend(it.spread_timestamps)

        if len(all_ts) < 2:
            # Spread count with no timestamps → mild signal
            score = min(total_spread / 1000, 0.5)
            return score, None, None

        all_ts_sorted = sorted(all_ts)
        window_seconds = (all_ts_sorted[-1] - all_ts_sorted[0]).total_seconds()
        if window_seconds <= 0:
            return 0.5, None, None

        # Shares per hour; normalise to [0,1]: >500/h ≈ viral
        spread_rate = total_spread / (window_seconds / 3600)
        score = min(spread_rate / 500, 1.0)
        return score, None, None

    async def score(self, cluster: StoryCluster) -> float:
        """Backward-compatible temporal score API."""
        score, _, _ = await self.score_with_signals(cluster)
        return score


def _unique_source_items(items: list) -> list:
    """Collapse duplicate sources to one entry per (key, name, tier).

    User submissions are appended to a cluster on every /v1/check call, so the
    same claim re-submitted repeatedly would otherwise add duplicate entries
    that shift its own source and cross-source scores (audit NEW-2).
    """
    seen: set = set()
    unique = []
    for item in items:
        key = (getattr(item, "source_key", ""), item.source_name, item.source_tier)
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


class SourceScorer:
    """
    Scores based on source credibility.
    Returns source_untrustworthiness = 1 − weighted_avg_credibility.
    """

    def score(self, cluster: StoryCluster) -> tuple[float, list[dict]]:
        """Returns (source_score, breakdown_list)."""
        items = _unique_source_items(cluster.items)
        total_weight = sum(it.source_credibility for it in items)
        if total_weight == 0:
            return 0.5, []

        weighted_avg_credibility = total_weight / len(items)
        source_score = 1.0 - weighted_avg_credibility

        breakdown = [
            {
                "source": it.source_name,
                "tier": it.source_tier,
                "credibility": it.source_credibility,
            }
            for it in items
        ]
        return source_score, breakdown


class CrossSourceScorer:
    """
    Scores based on disagreement across source tiers.
    0 = consensus, 1 = strong split between tiers.
    """

    def score(self, cluster: StoryCluster) -> float:
        items = _unique_source_items(cluster.items)
        if len(items) < 2:
            return 0.0

        tiers = [it.source_tier for it in items]
        min_tier = min(tiers)
        max_tier = max(tiers)

        if min_tier == max_tier:
            return 0.0   # all from same tier → no cross-tier signal

        # Normalised tier spread (0 = same tier, 1 = Tier 0 vs Tier 3)
        return min((max_tier - min_tier) / 3.0, 1.0)


# ---------------------------------------------------------------------------
# Topic tagging (cheap heuristic; replaced by MuRIL classifier in Phase 6)
# ---------------------------------------------------------------------------

def _extract_topic_tags(text: str) -> list[str]:
    from config.settings import HIGH_RISK_TOPICS
    tags = []
    lower = text.lower()
    for topic, keywords in HIGH_RISK_TOPICS.items():
        if any(kw.lower() in lower for kw in keywords):
            tags.append(topic)
    return tags


# ---------------------------------------------------------------------------
# Source gate (generalised — NOT per-topic special-casing)
# ---------------------------------------------------------------------------

def apply_source_gate(
    result: DetectionResult, items: list[NewsItem]
) -> DetectionResult:
    """
    For ANY high-risk story at or above FAKE_THRESHOLD, check whether a Tier 1
    source has confirmed or denied it before assigning a FAKE label.
    If no Tier 1 source: downgrade to UNVERIFIED and schedule recheck.
    """
    if result.final_score < FAKE_THRESHOLD:
        return result

    is_high_risk = any(tag in HIGH_RISK_TOPICS_FLAT for tag in result.topic_tags)
    if not is_high_risk:
        return result

    has_tier1 = any(it.source_tier <= 1 for it in items)
    if has_tier1:
        return result

    result.label = "UNVERIFIED"
    result.awaiting_tier1_confirmation = True
    result.explanation += (
        " [SOURCE GATE: high-risk topic, no Tier 1 confirmation; "
        "FAKE label withheld pending verification.]"
    )
    return result


# ---------------------------------------------------------------------------
# Main detector
# ---------------------------------------------------------------------------

class FakeNewsDetector:
    def __init__(self) -> None:
        self._content = ContentScorer()
        self._temporal = TemporalScorer()
        self._source = SourceScorer()
        self._cross = CrossSourceScorer()

    async def detect(
        self,
        cluster: StoryCluster,
        contradiction_flip: bool = False,
        contradiction_reference: Optional[str] = None,
        contradiction_polarity: str = "FAKE",
        propagated_label: Optional[str] = None,
    ) -> DetectionResult:
        """
        Run all four scorers, fuse scores, apply overrides and source gate.
        Never raises — all component failures default to 0.0.

        `contradiction_flip` is set by pipeline.process_item when a /v1/check
        claim explicitly negates a trusted reference story. It is applied last
        (after the source gate) so the verdict cannot be downgraded by a
        high-risk-topic gate. `contradiction_polarity` is REAL when the
        negated reference was itself a verified debunk (denying a false claim
        states a true one), otherwise FAKE.

        `propagated_label` is the explicit label of a near-exact seeded story
        the submission matched; it is a weaker signal than a Tier 0 verdict.
        """
        rep = cluster.representative
        items = cluster.items

        # --- Compute sub-scores (graceful fallback on any failure) ---
        try:
            (content_score, rag_verdict, rag_confidence,
             matched_source, matched_url, matched_title) = await self._content.score(cluster)
        except Exception as exc:
            logger.warning("ContentScorer failed (%s); using 0.0", exc)
            content_score, rag_verdict, rag_confidence = 0.0, None, None
            matched_source, matched_url, matched_title = None, None, None

        try:
            temporal_score, tgnn_score, virality_score = await self._temporal.score_with_signals(cluster)
        except Exception as exc:
            logger.warning("TemporalScorer failed (%s); using 0.0", exc)
            temporal_score = 0.0
            tgnn_score = None
            virality_score = None

        try:
            source_score, breakdown = self._source.score(cluster)
        except Exception as exc:
            logger.warning("SourceScorer failed (%s); using 0.5", exc)
            source_score, breakdown = 0.5, []

        try:
            cross_score = self._cross.score(cluster)
        except Exception as exc:
            logger.warning("CrossSourceScorer failed (%s); using 0.0", exc)
            cross_score = 0.0

        # --- Fuse ---
        final_score = (
            WEIGHT_CONTENT * content_score
            + WEIGHT_TEMPORAL * temporal_score
            + WEIGHT_SOURCE * source_score
            + WEIGHT_CROSS_SOURCE * cross_score
        )
        final_score = max(0.0, min(final_score, 1.0))

        # --- Tier 0 hard overrides ---
        fact_checker_verdict: Optional[str] = None
        floor_applied = False
        for item in items:
            from config.sources import SOURCE_REGISTRY
            src = SOURCE_REGISTRY.get(item.source_key)
            if src and is_tier0_override_eligible(src):
                if item.label in ("fake", "misleading"):
                    floored = max(final_score, TIER0_FAKE_FLOOR)
                    if floored != final_score:
                        floor_applied = True
                    final_score = floored
                    fact_checker_verdict = "FAKE"
                elif item.label in ("real", "true", "verified"):
                    floored = min(final_score, TIER0_REAL_CEILING)
                    if floored != final_score:
                        floor_applied = True
                    final_score = floored
                    fact_checker_verdict = "REAL"
                break   # first Tier 0 verdict wins

        # --- RAG-verdict floor (no clustered Tier 0 item, but RAG/Groq itself
        # is confident) --- see config.settings.RAG_FAKE_FLOOR for rationale.
        if fact_checker_verdict is None and rag_confidence is not None:
            if rag_verdict == "FAKE" and rag_confidence >= RAG_FLOOR_MIN_CONFIDENCE:
                floored = max(final_score, RAG_FAKE_FLOOR)
                if floored != final_score:
                    floor_applied = True
                final_score = floored
            elif rag_verdict == "REAL" and rag_confidence >= RAG_FLOOR_MIN_CONFIDENCE:
                floored = min(final_score, RAG_REAL_CEILING)
                if floored != final_score:
                    floor_applied = True
                final_score = floored

        # --- Explicit label of a near-exact known story ---
        known_label_applied = False
        if propagated_label in ("fake", "misleading"):
            if final_score < KNOWN_STORY_FAKE_FLOOR:
                known_label_applied = True
            final_score = max(final_score, KNOWN_STORY_FAKE_FLOOR)
        elif propagated_label in ("real", "true", "verified"):
            if final_score > KNOWN_STORY_REAL_CEILING:
                known_label_applied = True
            final_score = min(final_score, KNOWN_STORY_REAL_CEILING)

        # --- Label assignment ---
        if final_score >= FAKE_THRESHOLD:
            label = "FAKE"
        elif final_score <= REAL_THRESHOLD:
            label = "REAL"
        else:
            label = "UNVERIFIED"

        # Unverified user submissions with no fact-check, no RAG verdict and
        # no known-story label have no evidence FOR the claim, whether this is
        # the first submission or a later wording variant of the same novel
        # claim.  Absence of warning signals is not proof of truth.
        no_evidence_gate = (
            all(item.source_tier >= 3 for item in items)
            and rep.source_tier >= 3
            and fact_checker_verdict is None
            and rag_verdict is None
            and not known_label_applied
            and not contradiction_flip
            and label == "REAL"
        )
        if no_evidence_gate:
            label = "UNVERIFIED"

        # --- Coverage multiplier on confidence ---
        coverage = rep.rag_language_coverage
        coverage_mult = COVERAGE_MULTIPLIER.get(coverage, 0.60)
        raw_confidence = abs(final_score - 0.5) * 2   # 0=uncertain (near 0.5), 1=certain (near 0 or 1)
        confidence = raw_confidence * coverage_mult
        if floor_applied:
            confidence = max(confidence, RAG_FLOOR_MIN_CONFIDENCE)

        # --- Topic tags ---
        topic_tags = _extract_topic_tags(rep.title + " " + rep.content[:500])

        # --- Explanation (human-readable + debug breakdown) ---
        # Grounded in the FINAL label, not the raw RAG sub-signal alone — RAG
        # can suggest FAKE while source credibility or other signals still
        # pull the fused score to REAL/UNVERIFIED, and a sentence built from
        # rag_verdict in isolation could then contradict the label shown next
        # to it. Names the actual actor/finding wherever possible instead of
        # abstract phrases like "signals are mixed" that a reader can't act on.
        human_parts: list[str] = []

        def _quote(title: Optional[str]) -> str:
            if not title:
                return ""
            return title if len(title) <= 140 else title[:137] + "..."

        if fact_checker_verdict:
            checker_names = [s.get("source", "") for s in breakdown if s.get("tier") == 0]
            checker_str = checker_names[0] if checker_names else "a verified fact-checker"
            if fact_checker_verdict == "FAKE":
                human_parts.append(f"{checker_str} investigated this claim directly and found it false.")
            else:
                human_parts.append(f"{checker_str} investigated this claim directly and confirmed it is accurate.")
        elif matched_source and matched_title:
            quoted = _quote(matched_title)
            if label == "FAKE":
                human_parts.append(f'{matched_source} published a closely matching fact-check: "{quoted}"')
            elif label == "REAL":
                human_parts.append(f'This matches credible reporting from {matched_source}: "{quoted}"')
            else:
                human_parts.append(
                    f'{matched_source} has related coverage, but it doesn\'t clearly confirm or debunk '
                    f'this specific claim: "{quoted}"'
                )
        else:
            if label == "FAKE":
                human_parts.append(
                    "We didn't find a fact-check that names this exact claim, but the way it's written "
                    "and spreading matches patterns we usually see in false claims."
                )
            elif label == "REAL":
                human_parts.append(
                    "We didn't find a fact-check that names this exact claim, but nothing about how it's "
                    "written or spreading raises red flags."
                )
            else:
                human_parts.append(
                    "We couldn't find a fact-check or strong signal that confirms or debunks this claim."
                )

        if no_evidence_gate:
            human_parts.append(
                "There's no trusted source or fact-check behind this specific claim, "
                "so we're leaving it unverified rather than calling it true."
            )

        if source_score > 0.6:
            human_parts.append(
                "It's circulating mainly through low-credibility channels — unverified social accounts "
                "or forwards, not established news outlets."
            )
        if temporal_score > 0.5:
            human_parts.append("It's spreading unusually fast right now.")

        coverage_sentences = {
            "strong": "Fact-checking coverage in this language is strong, so we're fairly confident in this reading.",
            "partial": "Fact-checking coverage in this language is moderate — treat this with some caution.",
            "weak": "Fact-checking coverage in this language is limited, so this reading is less certain than usual.",
            "none": "There is little to no fact-checking coverage in this language — treat this reading with real caution.",
        }
        human_parts.append(coverage_sentences.get(coverage, "Fact-checker coverage in this language is unclear."))

        explanation = " ".join(human_parts)
        debug_explanation = (
            f"Score {final_score:.2f} (content={content_score:.2f}, "
            f"temporal={temporal_score:.2f}, source={source_score:.2f}, "
            f"cross={cross_score:.2f}). Coverage: {coverage}."
        )
        if fact_checker_verdict:
            debug_explanation = f"Tier 0 verdict: {fact_checker_verdict}. " + debug_explanation
        if floor_applied:
            debug_explanation = "Floor applied. " + debug_explanation
        if known_label_applied:
            debug_explanation = (
                f"Known-story label applied ({propagated_label}). " + debug_explanation
            )
        if no_evidence_gate:
            debug_explanation = "No-evidence gate applied. " + debug_explanation

        result = DetectionResult(
            cluster_id=cluster.cluster_id,
            headline=rep.title,
            content_score=content_score,
            temporal_score=temporal_score,
            source_score=source_score,
            cross_source_score=cross_score,
            final_score=final_score,
            label=label,
            confidence=confidence,
            explanation=explanation,
            source_breakdown=breakdown,
            language=rep.language,
            rag_language_coverage=coverage,
            fact_checker_verdict=fact_checker_verdict,
            floor_applied=floor_applied,
            rag_verdict=rag_verdict,
            rag_confidence=rag_confidence,
            matched_source=matched_source,
            matched_url=matched_url,
            matched_title=matched_title,
            tgnn_score=tgnn_score,
            virality_score=virality_score,
            debug_explanation=debug_explanation,
            topic_tags=topic_tags,
        )

        # --- Source gate (must run after label is set) ---
        result = apply_source_gate(result, items)

        # --- Coordination signals (best-effort, never fail detection) ---
        try:
            from actors.detector import detect_actors

            clusters = await detect_actors(items)
            if clusters:
                top_cluster = clusters[0]
                result.cib_detected = True
                result.actor_cluster_id = str(top_cluster.get("cluster_id"))
                result.explanation += " Coordinated amplification signals were detected for this story."
        except Exception as exc:
            logger.warning("Coordination detection failed (%s); continuing without CIB signal", exc)

        # Query-time contradiction guard, applied AFTER every other override
        # (including the source gate) so a verified reference cannot be
        # inherited by a claim that asserts the opposite of it.
        if contradiction_flip:
            reference_title = contradiction_reference or rep.title
            # No fact-checker and no score floor were involved — do not claim
            # otherwise in debug output or persisted records.
            result.fact_checker_verdict = None
            result.floor_applied = False
            result.contradiction_flip = True
            result.awaiting_tier1_confirmation = False
            if contradiction_polarity == "REAL":
                real_score = min(REAL_THRESHOLD - 0.05, 0.15)
                result.final_score = real_score
                result.label = "REAL"
                result.confidence = round(
                    abs(real_score - 0.5) * 2 * coverage_mult, 3
                )
                result.explanation = (
                    "This claim states the opposite of a verified false claim "
                    f'("{_quote(reference_title)}"), so it is accurate. It is '
                    "scored as the corrected claim rather than as a paraphrase "
                    "of the debunk."
                )
            else:
                fake_score = max(FAKE_THRESHOLD + 0.05, 0.85)
                result.final_score = fake_score
                result.label = "FAKE"
                result.confidence = round(
                    abs(fake_score - 0.5) * 2 * coverage_mult, 3
                )
                result.explanation = (
                    "This claim states the opposite of a verified true story "
                    f'("{_quote(reference_title)}"), so it is false. It is scored '
                    "as a new, contradictory claim rather than as a paraphrase of "
                    "the verified report."
                )
            result.debug_explanation = (
                f"Query-time contradiction guard applied "
                f"(polarity={contradiction_polarity}, no fact-checker involved). "
                + result.debug_explanation
            )

        logger.debug(
            "Cluster %s → label=%s score=%.3f confidence=%.3f coverage=%s",
            cluster.cluster_id, result.label, final_score, confidence, coverage,
        )
        return result
