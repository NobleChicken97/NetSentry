"""
Unit tests for api.serializers — PublicVerdict construction and safety rules.
"""

from api.serializers import PublicVerdict, to_public, to_public_dict, API_VERSION
from models.detector import DetectionResult


def _make_result(**overrides) -> DetectionResult:
    defaults = {
        "cluster_id": "test_cluster_1",
        "headline": "Test headline for serializer",
        "content_score": 0.6,
        "temporal_score": 0.4,
        "source_score": 0.3,
        "cross_source_score": 0.2,
        "final_score": 0.45,
        "label": "UNVERIFIED",
        "confidence": 0.45,
        "explanation": "Test explanation",
        "source_breakdown": [],
        "topic_tags": [],
        "language": "en",
        "rag_language_coverage": "strong",
    }
    defaults.update(overrides)
    return DetectionResult(**defaults)


class TestToPublic:
    def test_returns_public_verdict(self):
        result = _make_result()
        verdict = to_public(result, language="en")
        assert isinstance(verdict, PublicVerdict)

    def test_verdict_has_required_fields(self):
        result = _make_result()
        verdict = to_public(result, language="en")
        assert verdict.id == "test_cluster_1"
        assert verdict.headline == "Test headline for serializer"
        assert verdict.label in ("FAKE", "REAL", "UNVERIFIED")
        assert 0.0 <= verdict.confidence <= 1.0

    def test_coverage_warning_set_for_weak_language(self):
        result = _make_result(rag_language_coverage="weak")
        verdict = to_public(result, language="pa")
        assert verdict.coverage_warning is not None
        assert "Limited" in verdict.coverage_warning

    def test_coverage_warning_set_for_none_coverage(self):
        result = _make_result(rag_language_coverage="none")
        verdict = to_public(result, language="xx")
        assert verdict.coverage_warning is not None
        assert "No fact-checker" in verdict.coverage_warning

    def test_coverage_warning_set_for_partial_coverage(self):
        # Tamil/Bengali/Telugu/Gujarati are "partial": fact-checking exists but
        # is thinner, so a softer (non-blocking) warning must still be surfaced.
        result = _make_result(rag_language_coverage="partial")
        verdict = to_public(result, language="ta")
        assert verdict.coverage_warning is not None
        assert "Partial" in verdict.coverage_warning

    def test_no_coverage_warning_for_strong_language(self):
        result = _make_result(rag_language_coverage="strong")
        verdict = to_public(result, language="en")
        assert verdict.coverage_warning is None

    def test_debug_mode_includes_breakdown(self):
        result = _make_result()
        verdict = to_public(result, language="en", debug=True)
        assert verdict.score_breakdown is not None
        assert "final_score" in verdict.score_breakdown

    def test_no_breakdown_without_debug(self):
        result = _make_result()
        verdict = to_public(result, language="en", debug=False)
        assert verdict.score_breakdown is None

    def test_source_gate_explanation_appended(self):
        result = _make_result(awaiting_tier1_confirmation=True)
        verdict = to_public(result, language="en")
        assert "withheld pending verification" in verdict.explanation

    def test_submitted_language_wins_over_stored_verdict_language(self):
        # On a cross-request cluster match the stored result can belong to a
        # different-language anchor; the submitted text's language must win.
        result = _make_result(language="ta")
        verdict = to_public(result, language="te")
        assert verdict.language == "te"

    def test_language_falls_back_to_stored_when_not_passed(self):
        result = _make_result(language="ta")
        verdict = to_public(result)
        assert verdict.language == "ta"

    def test_submitted_coverage_overrides_stored_coverage(self):
        result = _make_result(rag_language_coverage="partial")
        verdict = to_public(result, language="pa", coverage="weak")
        assert verdict.coverage_warning is not None
        assert "Limited" in verdict.coverage_warning


class TestSubmittedIdentity:
    """NEW-1: the public id/headline describe the SUBMITTED text, not the
    cluster anchor item reused by a cross-request cluster match."""

    def test_submitted_identity_wins_over_cluster_anchor(self):
        verdict = to_public(
            _make_result(),
            submitted_id="abcdef0123456789",
            submitted_headline="The text the caller actually sent",
        )
        assert verdict.id == "abcdef0123456789"
        assert verdict.headline == "The text the caller actually sent"
        # the reused cluster is still reported, but separately
        assert verdict.cluster_id == "test_cluster_1"

    def test_cluster_identity_used_when_nothing_submitted(self):
        verdict = to_public(_make_result())
        assert verdict.id == "test_cluster_1"
        assert verdict.headline == "Test headline for serializer"
        assert verdict.cluster_id == "test_cluster_1"

    def test_to_public_dict_forwards_submitted_identity(self):
        d = to_public_dict(
            _make_result(),
            submitted_id="abcdef0123456789",
            submitted_headline="The text the caller actually sent",
        )
        assert d["id"] == "abcdef0123456789"
        assert d["headline"] == "The text the caller actually sent"
        assert d["cluster_id"] == "test_cluster_1"


class TestToPublicDict:
    def test_returns_dict(self):
        result = _make_result()
        d = to_public_dict(result, language="en")
        assert isinstance(d, dict)
        assert "id" in d
        assert "label" in d

    def test_dict_submitted_language_wins(self):
        result = _make_result(language="ta")
        d = to_public_dict(result, language="te")
        assert d["language"] == "te"

    def test_dict_has_api_version(self):
        result = _make_result()
        d = to_public_dict(result, language="en")
        assert d["api_version"] == API_VERSION

    def test_debug_false_strips_breakdown(self):
        result = _make_result()
        d = to_public_dict(result, language="en", debug=False)
        assert "score_breakdown" not in d or d.get("score_breakdown") is None
