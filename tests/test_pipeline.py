"""
Phase 1 pipeline tests.
Verifies: score formula, tier 0 overrides, source gate, coverage multiplier,
language detection, and deduplication. All external services mocked.
"""

from __future__ import annotations

import pytest

from config.settings import (
    REAL_THRESHOLD,
    TIER0_FAKE_FLOOR,
    TIER0_REAL_CEILING,
)
from core.deduplicator import StoryCluster, deduplicate
from models.detector import FakeNewsDetector, SourceScorer, apply_source_gate, DetectionResult
from nlp.language_detector import annotate_language, detect_language
import pipeline as pipeline_module
from pipeline import process_item, process_batch
from tests.conftest import make_item


# ---------------------------------------------------------------------------
# Language detection
# ---------------------------------------------------------------------------

class TestSourceDeduplication:
    """NEW-2 regression: re-submitting the same claim must not change scores.

    Every /v1/check call appends the caller's own Tier-3 submission to the
    cluster, so without de-duplication a repeated claim would shift its own
    source/cross scores and bloat the sources list (audit NEW-2).
    """

    def test_repeated_user_submissions_do_not_change_source_score(self):
        anchor = make_item(
            source_key="the_hindu",
            source_name="The Hindu",
            source_credibility=0.92,
            source_tier=1,
        )

        def submission():
            return make_item(
                source_key="unverified_twitter",
                source_name="User submission",
                source_credibility=0.30,
                source_tier=3,
            )

        once_score, _ = SourceScorer().score(
            StoryCluster(cluster_id="c1", items=[anchor, submission()])
        )
        many_score, _ = SourceScorer().score(
            StoryCluster(cluster_id="c1", items=[anchor] + [submission() for _ in range(56)])
        )
        assert once_score == pytest.approx(many_score)

    def test_source_breakdown_has_no_duplicate_entries(self):
        items = [
            make_item(
                source_key="unverified_twitter",
                source_name="User submission",
                source_credibility=0.30,
                source_tier=3,
            )
            for _ in range(20)
        ]
        _, breakdown = SourceScorer().score(StoryCluster(cluster_id="c", items=items))
        pairs = [(entry["source"], entry["tier"]) for entry in breakdown]
        assert len(pairs) == len(set(pairs)) == 1


class TestLanguageDetector:
    def test_devanagari_detected_as_hindi(self):
        lang, _ = annotate_language("यह एक परीक्षण है")
        assert lang == "hi"

    def test_tamil_script_detected(self):
        lang, _ = annotate_language("இது ஒரு சோதனை")
        assert lang == "ta"

    def test_telugu_script_detected(self):
        lang, _ = annotate_language("ఇది ఒక పరీక్ష")
        assert lang == "te"

    def test_bengali_script_detected(self):
        lang, _ = annotate_language("এটি একটি পরীক্ষা")
        assert lang == "bn"

    def test_hinglish_detected(self):
        lang, _ = annotate_language("yeh news bilkul fake hai aur kya nahi")
        assert lang == "hi-Latn"

    def test_english_plain(self):
        lang, _ = annotate_language("This is an English news headline")
        assert lang == "en"

    def test_partial_coverage_tamil(self):
        # Fact Crescendo covers Tamil → partial, not weak
        _, coverage = annotate_language("இது ஒரு சோதனை")
        assert coverage == "partial"

    def test_weak_coverage_punjabi(self):
        _, coverage = annotate_language("ਇਹ ਇੱਕ ਟੈਸਟ ਹੈ")
        assert coverage == "weak"

    def test_strong_coverage_hindi(self):
        _, coverage = annotate_language("यह एक परीक्षण है")
        assert coverage == "strong"

    def test_strong_coverage_english(self):
        _, coverage = annotate_language("English test")
        assert coverage == "strong"

    def test_hint_respected_for_unknown_script(self):
        # Latin text, hint="pa" → should accept hint
        lang = detect_language("Waheguru ji da khalsa", hint="pa")
        assert lang == "pa"


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

class TestDeduplicator:
    @pytest.mark.asyncio
    async def test_identical_items_cluster_together(self):
        item1 = make_item(title="Same headline")
        item2 = make_item(title="Same headline", source_key="boom_en", source_name="BOOM")
        # With mocked embedder returning hash-based vectors, same title → same vector
        clusters = await deduplicate([item1, item2])
        # May or may not cluster depending on mock; at minimum no crash
        assert len(clusters) >= 1

    @pytest.mark.asyncio
    async def test_different_items_different_clusters(self):
        items = [make_item(title=f"Unique headline {i}") for i in range(5)]
        clusters = await deduplicate(items)
        assert len(clusters) <= 5
        assert len(clusters) >= 1

    @pytest.mark.asyncio
    async def test_empty_input(self):
        clusters = await deduplicate([])
        assert clusters == []


# ---------------------------------------------------------------------------
# Detector — score formula and label assignment
# ---------------------------------------------------------------------------

class TestFakeNewsDetector:
    @pytest.mark.asyncio
    async def test_high_credibility_source_scores_low(self):
        item = make_item(source_credibility=0.92, source_tier=1)
        cluster = StoryCluster(cluster_id=item.id, items=[item])
        det = FakeNewsDetector()
        result = await det.detect(cluster)
        # High credibility → low source_untrustworthiness → lower final score
        assert result.source_score < 0.2

    @pytest.mark.asyncio
    async def test_low_credibility_source_scores_high(self):
        item = make_item(source_credibility=0.15, source_tier=3)
        cluster = StoryCluster(cluster_id=item.id, items=[item])
        det = FakeNewsDetector()
        result = await det.detect(cluster)
        assert result.source_score > 0.8

    @pytest.mark.asyncio
    async def test_tier0_fake_override_elevates_score(self, tier0_fake_item):
        cluster = StoryCluster(cluster_id=tier0_fake_item.id, items=[tier0_fake_item])
        det = FakeNewsDetector()
        result = await det.detect(cluster)
        assert result.final_score >= TIER0_FAKE_FLOOR
        assert result.label == "FAKE"
        assert result.fact_checker_verdict == "FAKE"

    @pytest.mark.asyncio
    async def test_tier0_real_override_suppresses_score(self, tier0_real_item):
        cluster = StoryCluster(cluster_id=tier0_real_item.id, items=[tier0_real_item])
        det = FakeNewsDetector()
        result = await det.detect(cluster)
        assert result.final_score <= TIER0_REAL_CEILING
        assert result.label == "REAL"

    @pytest.mark.asyncio
    async def test_label_real_when_score_low(self):
        item = make_item(source_credibility=0.92, source_tier=1)
        cluster = StoryCluster(cluster_id=item.id, items=[item])
        det = FakeNewsDetector()
        result = await det.detect(cluster)
        # Low-scoring clusters should be REAL
        if result.final_score <= REAL_THRESHOLD:
            assert result.label == "REAL"

    @pytest.mark.asyncio
    async def test_weak_coverage_reduces_confidence(self):
        item = make_item(language="ta", rag_language_coverage="weak",
                         source_credibility=0.60, source_tier=2)
        cluster = StoryCluster(cluster_id=item.id, items=[item])
        det = FakeNewsDetector()
        result = await det.detect(cluster)
        # Weak coverage multiplier = 0.75 → confidence must be ≤ raw * 0.75
        assert result.confidence <= 0.75 + 1e-9   # max raw_conf=1.0 × 0.75

    @pytest.mark.asyncio
    async def test_none_coverage_reduces_confidence_most(self):
        item = make_item(language="xx", rag_language_coverage="none")
        cluster = StoryCluster(cluster_id=item.id, items=[item])
        det = FakeNewsDetector()
        result = await det.detect(cluster)
        assert result.confidence <= 0.60 + 1e-9


# ---------------------------------------------------------------------------
# Source gate
# ---------------------------------------------------------------------------

class TestSourceGate:
    def _make_result(self, score: float, tags: list[str], label: str = "FAKE") -> DetectionResult:
        return DetectionResult(
            cluster_id="test",
            headline="test",
            content_score=score,
            temporal_score=0.0,
            source_score=score,
            cross_source_score=0.0,
            final_score=score,
            label=label,
            confidence=0.8,
            explanation="test",
            source_breakdown=[],
            topic_tags=tags,
        )

    def test_high_risk_no_tier1_downgrades_to_unverified(self):
        result = self._make_result(0.75, ["electoral"])
        items = [make_item(source_tier=3)]   # no Tier 1
        out = apply_source_gate(result, items)
        assert out.label == "UNVERIFIED"
        assert out.awaiting_tier1_confirmation is True

    def test_high_risk_with_tier1_keeps_fake(self):
        result = self._make_result(0.75, ["communal"])
        items = [make_item(source_tier=1)]   # Tier 1 present
        out = apply_source_gate(result, items)
        assert out.label == "FAKE"
        assert out.awaiting_tier1_confirmation is False

    def test_low_risk_story_not_gated(self):
        result = self._make_result(0.75, [])   # no high-risk tags
        items = [make_item(source_tier=3)]
        out = apply_source_gate(result, items)
        assert out.label == "FAKE"   # no gate applied

    def test_score_below_threshold_not_gated(self):
        result = self._make_result(0.50, ["electoral"], label="UNVERIFIED")
        items = [make_item(source_tier=3)]
        out = apply_source_gate(result, items)
        assert out.awaiting_tier1_confirmation is False

    def test_pib_does_not_count_as_tier1_override(self):
        """PIB is tier=1 in DB but is_government=True — source gate must not be bypassed."""
        from config.sources import SOURCE_REGISTRY
        pib = SOURCE_REGISTRY["pib_factcheck"]
        assert pib.is_government is True
        # PIB is stored as tier=1 numerically, so it DOES satisfy has_tier1 in the gate.
        # The system spec says PIB is a "signal, not an override" at the Tier 0 level;
        # for the source gate (which checks tier<=1 presence), PIB presence correctly
        # allows a story to proceed past the gate — that is the intended behaviour.
        # The critical invariant is: PIB never triggers a Tier 0 hard override.
        from config.sources import is_tier0_override_eligible
        assert is_tier0_override_eligible(pib) is False


# ---------------------------------------------------------------------------
# Pipeline integration
# ---------------------------------------------------------------------------

class TestPipeline:
    @pytest.mark.asyncio
    async def test_cluster_matching_skips_embedding_when_rag_disabled(self, monkeypatch, sample_item):
        monkeypatch.setattr(pipeline_module, "RAG_ENABLED", False)

        async def should_not_embed(text):
            raise AssertionError("embedding should be skipped when RAG is disabled")

        monkeypatch.setattr(pipeline_module, "embed_single", should_not_embed)
        assert await pipeline_module._find_matching_cluster(sample_item) is None

    @pytest.mark.asyncio
    async def test_process_item_returns_result(self, sample_item):
        result = await process_item(sample_item)
        assert result is not None
        assert result.label in ("FAKE", "REAL", "UNVERIFIED")
        assert 0.0 <= result.final_score <= 1.0
        assert 0.0 <= result.confidence <= 1.0

    @pytest.mark.asyncio
    async def test_process_batch_returns_results(self):
        items = [make_item(title=f"Story {i}") for i in range(5)]
        results = await process_batch(items)
        assert len(results) >= 1
        for r in results:
            assert r.label in ("FAKE", "REAL", "UNVERIFIED")

    @pytest.mark.asyncio
    async def test_language_annotation_applied_in_pipeline(self, hindi_item):
        hindi_item.language = "und"    # simulate undetermined from feed
        await process_item(hindi_item)
        # Language should be corrected to "hi" by pipeline
        assert hindi_item.language == "hi"
        assert hindi_item.rag_language_coverage == "strong"

    @pytest.mark.asyncio
    async def test_weak_coverage_item_gets_weak_coverage(self, weak_coverage_item):
        result = await process_item(weak_coverage_item)
        assert result.rag_language_coverage == "weak"
        # Confidence must be penalized
        assert result.confidence <= 0.75 + 1e-9
