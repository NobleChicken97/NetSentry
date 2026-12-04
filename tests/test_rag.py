"""
Phase 2 RAG layer tests.
Covers: all three similarity bands, Qdrant unreachable, Groq unset/down,
coverage multiplier penalties, and verdict mapping. No network access.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from config.settings import COVERAGE_MULTIPLIER
from rag.embedder import build_rag_text
from rag.knowledge_base import KBMatch, KnowledgeBase
from rag.rag_scorer import RAGScorer, RAGVerdict, _verdict_to_fake_score


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_match(similarity: float, verdict: str = "fake", language: str = "en") -> KBMatch:
    return KBMatch(
        title="Matched fact-check",
        content="Fact-checker analysis text",
        source="AltNews",
        verdict=verdict,
        url="https://altnews.in/example",
        language=language,
        rag_language_coverage="strong",
        similarity=similarity,
    )


def make_scorer(matches: list[KBMatch]) -> RAGScorer:
    kb = KnowledgeBase()
    kb.search = AsyncMock(return_value=matches)
    return RAGScorer(kb=kb)


FAKE_VECTOR = [0.1] * 384


@pytest.fixture(autouse=True)
def mock_embed_claim(monkeypatch):
    async def fake_embed(title, content=""):
        return FAKE_VECTOR
    monkeypatch.setattr("rag.rag_scorer.embed_claim", fake_embed)
    return fake_embed


# ---------------------------------------------------------------------------
# Embedder text format
# ---------------------------------------------------------------------------

class TestEmbedder:
    def test_rag_text_format_matches_ingester(self):
        text = build_rag_text("Headline", "x" * 500)
        assert text == "Headline " + "x" * 200

    def test_rag_text_title_only(self):
        assert build_rag_text("Headline") == "Headline"


# ---------------------------------------------------------------------------
# Similarity band 1: > 0.92 → direct verdict, no LLM
# ---------------------------------------------------------------------------

class TestHighSimilarityBand:
    @pytest.mark.asyncio
    async def test_high_sim_fake_verdict(self):
        scorer = make_scorer([make_match(0.95, "fake")])
        result = await scorer.score("EVM hacking claim")
        assert result is not None
        assert result.verdict == "FAKE"
        assert result.fake_score == 0.9
        assert result.used_llm is False

    @pytest.mark.asyncio
    async def test_high_sim_real_verdict(self):
        scorer = make_scorer([make_match(0.95, "real")])
        result = await scorer.score("Supreme Court ruling")
        assert result is not None
        assert result.verdict == "REAL"
        assert result.fake_score == 0.1

    @pytest.mark.asyncio
    async def test_high_sim_confidence_is_sim_times_coverage(self):
        scorer = make_scorer([make_match(0.95, "fake")])
        result = await scorer.score("English claim text")
        # English → strong coverage → mult 1.00
        assert result.confidence == pytest.approx(0.95 * 1.00)


# ---------------------------------------------------------------------------
# Similarity band 2: 0.40–0.75 → Groq, fallback to similarity
# ---------------------------------------------------------------------------

class TestMidSimilarityBand:
    @pytest.mark.asyncio
    async def test_groq_unset_falls_back_to_similarity(self, monkeypatch):
        monkeypatch.setattr("rag.rag_scorer.GROQ_API_KEY", None)
        scorer = make_scorer([make_match(0.60, "fake")])
        result = await scorer.score("Ambiguous claim")
        assert result is not None
        assert result.used_llm is False
        # Blended score: 0.5 + (0.9-0.5)*0.6 = 0.74
        assert result.fake_score == pytest.approx(0.74)
        assert result.verdict == "FAKE"

    @pytest.mark.asyncio
    async def test_groq_used_when_available(self, monkeypatch):
        monkeypatch.setattr("rag.rag_scorer.GROQ_API_KEY", "test-key")
        scorer = make_scorer([make_match(0.60, "fake")])
        scorer._ask_groq = AsyncMock(return_value=("FAKE", 0.8))
        result = await scorer.score("Ambiguous claim")
        assert result is not None
        assert result.used_llm is True
        assert result.verdict == "FAKE"
        assert result.confidence == pytest.approx(0.8 * 1.00)

    @pytest.mark.asyncio
    async def test_groq_network_error_falls_back(self, monkeypatch):
        monkeypatch.setattr("rag.rag_scorer.GROQ_API_KEY", "test-key")
        scorer = make_scorer([make_match(0.55, "real")])
        scorer._ask_groq = AsyncMock(return_value=None)   # simulates Groq down
        result = await scorer.score("Ambiguous claim")
        assert result is not None
        assert result.used_llm is False
        # Blended: 0.5 + (0.1-0.5)*0.55 = 0.28 → REAL
        assert result.verdict == "REAL"


# ---------------------------------------------------------------------------
# Similarity band 3: < 0.40 → None (heuristic takes over)
# ---------------------------------------------------------------------------

class TestLowSimilarityBand:
    @pytest.mark.asyncio
    async def test_low_sim_returns_none(self):
        scorer = make_scorer([make_match(0.30, "fake")])
        result = await scorer.score("Unrelated claim")
        assert result is None

    @pytest.mark.asyncio
    async def test_no_matches_returns_none(self):
        scorer = make_scorer([])
        result = await scorer.score("Brand new claim")
        assert result is None


# ---------------------------------------------------------------------------
# Graceful degradation
# ---------------------------------------------------------------------------

class TestDegradation:
    @pytest.mark.asyncio
    async def test_rag_scorer_can_be_disabled_without_embedding(self, monkeypatch):
        monkeypatch.setattr("rag.rag_scorer.RAG_ENABLED", False)

        async def should_not_embed(title, content=""):
            raise AssertionError("embedding should be skipped when RAG is disabled")

        monkeypatch.setattr("rag.rag_scorer.embed_claim", should_not_embed)
        scorer = make_scorer([make_match(0.95, "fake")])

        assert await scorer.score("Any claim") is None

    @pytest.mark.asyncio
    async def test_qdrant_search_failure_returns_none(self):
        kb = KnowledgeBase()
        kb.search = AsyncMock(return_value=[])   # search() returns [] on failure
        scorer = RAGScorer(kb=kb)
        result = await scorer.score("Any claim")
        assert result is None

    @pytest.mark.asyncio
    async def test_embedding_failure_returns_none(self, monkeypatch):
        async def broken_embed(title, content=""):
            return None
        monkeypatch.setattr("rag.rag_scorer.embed_claim", broken_embed)
        scorer = make_scorer([make_match(0.90, "fake")])
        result = await scorer.score("Any claim")
        assert result is None

    @pytest.mark.asyncio
    async def test_kb_search_returns_empty_on_client_failure(self):
        kb = KnowledgeBase(url="http://nonexistent:1")
        # _get_client may succeed in constructing, but search must not raise
        matches = await kb.search([0.1] * 384)
        assert matches == []


# ---------------------------------------------------------------------------
# Coverage multiplier — the weak-language honesty rule
# ---------------------------------------------------------------------------

class TestCoveragePenalty:
    @pytest.mark.asyncio
    async def test_punjabi_claim_penalized(self):
        scorer = make_scorer([make_match(0.95, "fake", language="pa")])
        # Gurmukhi script text → detected as pa → weak coverage → mult 0.75
        result = await scorer.score("ਇਹ ਇੱਕ ਜਾਅਲੀ ਖ਼ਬਰ ਦਾ ਦਾਅਵਾ ਹੈ")
        assert result is not None
        assert result.rag_language_coverage == "weak"
        assert result.confidence == pytest.approx(0.95 * COVERAGE_MULTIPLIER["weak"])

    @pytest.mark.asyncio
    async def test_hindi_claim_not_penalized(self):
        scorer = make_scorer([make_match(0.95, "fake", language="hi")])
        result = await scorer.score("यह एक फर्जी खबर का दावा है")
        assert result is not None
        assert result.rag_language_coverage == "strong"
        assert result.confidence == pytest.approx(0.95 * 1.00)

    @pytest.mark.asyncio
    async def test_bengali_claim_partial_penalty(self):
        scorer = make_scorer([make_match(0.95, "fake", language="bn")])
        result = await scorer.score("এটি একটি ভুয়া খবরের দাবি")
        assert result is not None
        assert result.rag_language_coverage == "partial"
        assert result.confidence == pytest.approx(0.95 * COVERAGE_MULTIPLIER["partial"])


# ---------------------------------------------------------------------------
# Verdict mapping
# ---------------------------------------------------------------------------

class TestVerdictMapping:
    def test_fake_verdicts(self):
        for v in ("fake", "false", "misleading", "fabricated", "FAKE"):
            assert _verdict_to_fake_score(v) == 0.9

    def test_real_verdicts(self):
        for v in ("real", "true", "verified", "REAL"):
            assert _verdict_to_fake_score(v) == 0.1

    def test_unknown_verdict_is_neutral(self):
        assert _verdict_to_fake_score("unverified") == 0.5
        assert _verdict_to_fake_score("gibberish") == 0.5


# ---------------------------------------------------------------------------
# Detector integration — RAG injected into ContentScorer
# ---------------------------------------------------------------------------

class TestDetectorIntegration:
    @pytest.mark.asyncio
    async def test_content_scorer_uses_rag_verdict(self):
        from core.deduplicator import StoryCluster
        from models.detector import ContentScorer
        from tests.conftest import make_item

        item = make_item(title="Viral EVM claim")
        cluster = StoryCluster(cluster_id=item.id, items=[item])

        cs = ContentScorer()
        mock_rag = AsyncMock()
        mock_rag.score = AsyncMock(return_value=RAGVerdict(
            verdict="FAKE", confidence=0.85, fake_score=0.9,
            max_similarity=0.88, rag_language_coverage="strong",
        ))
        cs._rag = mock_rag

        score, verdict, confidence, matched_source, matched_url, matched_title = await cs.score(cluster)
        assert score == 0.9
        assert verdict == "FAKE"
        assert confidence == 0.85

    @pytest.mark.asyncio
    async def test_content_scorer_falls_back_when_rag_none(self):
        from core.deduplicator import StoryCluster
        from models.detector import ContentScorer
        from tests.conftest import make_item

        item = make_item(title="Some new claim")
        cluster = StoryCluster(cluster_id=item.id, items=[item])

        cs = ContentScorer()
        mock_rag = AsyncMock()
        mock_rag.score = AsyncMock(return_value=None)
        cs._rag = mock_rag

        score, verdict, confidence, matched_source, matched_url, matched_title = await cs.score(cluster)
        assert verdict is None       # heuristic path
        assert 0.0 <= score <= 1.0

    @pytest.mark.asyncio
    async def test_content_scorer_uses_classifier_when_rag_has_no_signal(self):
        from core.deduplicator import StoryCluster
        from models.detector import ContentScorer
        from tests.conftest import make_item

        item = make_item(title="A claim without a RAG match")
        cluster = StoryCluster(cluster_id=item.id, items=[item])

        cs = ContentScorer()
        cs._rag = AsyncMock()
        cs._rag.score = AsyncMock(return_value=None)
        cs._classifier = SimpleNamespace(score=lambda text: 0.87)

        score, verdict, confidence, matched_source, matched_url, matched_title = await cs.score(cluster)
        assert score == 0.87
        assert verdict is None
        assert confidence is None

    @pytest.mark.asyncio
    async def test_content_scorer_survives_rag_exception(self):
        from core.deduplicator import StoryCluster
        from models.detector import ContentScorer
        from tests.conftest import make_item

        item = make_item(title="Some claim")
        cluster = StoryCluster(cluster_id=item.id, items=[item])

        cs = ContentScorer()
        mock_rag = AsyncMock()
        mock_rag.score = AsyncMock(side_effect=RuntimeError("boom"))
        cs._rag = mock_rag

        score, verdict, confidence, matched_source, matched_url, matched_title = await cs.score(cluster)
        assert verdict is None
        assert 0.0 <= score <= 1.0
