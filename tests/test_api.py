"""
Phase 4 API tests.
Covers: auth (401/valid key), public serializer field stripping,
coverage_warning presence, /v1/check flow, health endpoint, 404s.
All backends mocked — no network, no Postgres, no Redis.
"""

from __future__ import annotations


import hashlib

import pytest
from fastapi.testclient import TestClient

import api.middleware.auth as auth_mw
import api.routes.stories as stories_routes
from api.main import app
from api.serializers import to_public, to_public_dict
from models.detector import DetectionResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_result(
    label: str = "FAKE",
    coverage: str = "strong",
    awaiting: bool = False,
    explanation: str = "Score 0.75 explanation.",
    final_score: float = 0.75,
) -> DetectionResult:
    return DetectionResult(
        cluster_id="abc123def4567890",
        headline="Test headline",
        content_score=0.8,
        temporal_score=0.5,
        source_score=0.7,
        cross_source_score=0.3,
        final_score=final_score,
        label=label,
        confidence=0.8,
        explanation=explanation,
        source_breakdown=[{"source": "Unverified Twitter", "tier": 3, "credibility": 0.30}],
        rag_language_coverage=coverage,
        awaiting_tier1_confirmation=awaiting,
        topic_tags=["electoral"],
    )


class FakeStore:
    available = True

    def __init__(self, results=None):
        self._results = results or {}

    async def get_top_n(self, n=20, language=None):
        return list(self._results.values())[:n]

    async def get_result(self, cluster_id):
        return self._results.get(cluster_id)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(auth_mw, "API_MASTER_KEY", "test-master-key")
    result = make_result()
    store = FakeStore({result.cluster_id: result})
    with TestClient(app, raise_server_exceptions=False) as c:
        # Lifespan ran on context entry and wired the real (degraded) store;
        # override with the fake AFTER startup so routes see test data.
        stories_routes.set_backends(store, None)
        yield c


HEADERS = {"X-API-Key": "test-master-key"}


# ---------------------------------------------------------------------------
# Public serializer
# ---------------------------------------------------------------------------

class TestPublicSerializer:
    def test_internal_fields_stripped(self):
        d = to_public_dict(make_result())
        for forbidden in ("content_score", "temporal_score", "source_score",
                          "cross_source_score", "final_score",
                          "rag_verdict", "source_breakdown"):
            assert forbidden not in d

    def test_temporal_and_coordination_fields_exposed(self):
        r = make_result()
        r.tgnn_score = 0.62
        r.virality_score = 0.71
        r.cib_detected = True
        r.actor_cluster_id = "cluster-1"
        d = to_public_dict(r)
        assert d["tgnn_score"] == 0.62
        assert d["virality_score"] == 0.71
        assert d["cib_detected"] is True
        assert d["actor_cluster_id"] == "cluster-1"


class TestCheckSubmittedIdentity:
    """NEW-1 regression: POST /v1/check must describe the CALLER's own text.

    The pipeline reuses an already-scored cluster when a submission is a near
    match (``pipeline.CHECK_MATCH_SIMILARITY_THRESHOLD``), so the detector's
    ``result.cluster_id`` / ``result.headline`` can belong to a *different*
    caller's anchor item. The response must carry the submitted text's own id
    and headline and expose the reused cluster separately.
    """

    def test_headline_and_id_describe_submitted_text(self, client, monkeypatch):
        anchor = make_result(label="UNVERIFIED", final_score=0.5)
        # the anchor came from an EARLIER caller: different id and headline
        assert anchor.cluster_id == "abc123def4567890"
        assert anchor.headline == "Test headline"

        async def fake_process_item(item):
            return anchor

        monkeypatch.setattr("pipeline.process_item", fake_process_item)

        text = "Heavy monsoon rains forced the Chennai metro to suspend services today"
        resp = client.post("/v1/check", json={"text": text}, headers=HEADERS)

        assert resp.status_code == 200
        body = resp.json()
        expected_id = hashlib.sha256(f"check:{text}".encode()).hexdigest()[:16]
        assert body["id"] == expected_id
        assert body["headline"] == text
        # the reused cluster is still reported, but separately from the id
        assert body["cluster_id"] == "abc123def4567890"


class TestDegenerateInputRejected:
    """C-1/M-5 regression: unverifiable input yields no verdict and no citation.

    Degenerate submissions used to score FAKE at confidence 0.7 while citing an
    unrelated fact-check; they must now be rejected before scoring (audit C-1),
    and control characters must never reach persistence (audit M-5).
    """

    @pytest.mark.parametrize(
        "text",
        [
            "a" * 5000,
            chr(0x1F6A8) * 12,
            (chr(0x0939) + chr(0x0948)) * 300,
            "A" * 20 + chr(0) + "B" * 20,
        ],
    )
    def test_degenerate_input_never_fake(self, client, text):
        resp = client.post("/v1/check", json={"text": text}, headers=HEADERS)
        assert resp.status_code == 422
        assert "INSUFFICIENT_INPUT" in resp.text

    def test_source_gate_debug_text_stripped(self):
        r = make_result(explanation="Score 0.75. [SOURCE GATE: high-risk topic, no Tier 1 confirmation; FAKE label withheld pending verification.]")
        v = to_public(r)
        assert "[SOURCE GATE" not in v.explanation

    def test_coverage_warning_for_weak(self):
        v = to_public(make_result(coverage="weak"))
        assert v.coverage_warning is not None
        assert "Limited fact-checker coverage" in v.coverage_warning

    def test_coverage_warning_for_none(self):
        v = to_public(make_result(coverage="none"))
        assert v.coverage_warning is not None

    def test_no_coverage_warning_for_strong(self):
        v = to_public(make_result(coverage="strong"))
        assert v.coverage_warning is None

    def test_awaiting_tier1_gets_human_explanation(self):
        v = to_public(make_result(awaiting=True))
        assert "withheld pending verification" in v.explanation

    def test_sources_have_only_name_and_tier(self):
        v = to_public(make_result())
        assert v.sources == [{"name": "Unverified Twitter", "tier": 3}]


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

class TestAuth:
    def test_missing_key_returns_401(self, client):
        resp = client.get("/v1/stories/top")
        assert resp.status_code == 401

    def test_invalid_key_returns_401(self, client):
        resp = client.get("/v1/stories/top", headers={"X-API-Key": "wrong"})
        assert resp.status_code == 401

    def test_valid_master_key_accepted(self, client):
        resp = client.get("/v1/stories/top", headers=HEADERS)
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# Stories endpoints
# ---------------------------------------------------------------------------

class TestStories:
    def test_top_returns_stories(self, client):
        resp = client.get("/v1/stories/top?n=5", headers=HEADERS)
        assert resp.status_code == 200
        body = resp.json()
        assert body["api_version"] == "v1"
        assert body["count"] == 1
        assert body["stories"][0]["label"] == "FAKE"

    def test_top_stories_have_no_internal_fields(self, client):
        resp = client.get("/v1/stories/top", headers=HEADERS)
        story = resp.json()["stories"][0]
        assert "final_score" not in story
        assert "source_breakdown" not in story

    def test_get_story_by_id(self, client):
        resp = client.get("/v1/stories/abc123def4567890", headers=HEADERS)
        assert resp.status_code == 200
        assert resp.json()["id"] == "abc123def4567890"

    def test_get_unknown_story_404(self, client):
        resp = client.get("/v1/stories/nonexistent00000", headers=HEADERS)
        assert resp.status_code == 404

    def test_n_validation(self, client):
        resp = client.get("/v1/stories/top?n=0", headers=HEADERS)
        assert resp.status_code == 422
        resp = client.get("/v1/stories/top?n=101", headers=HEADERS)
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# Check endpoint
# ---------------------------------------------------------------------------

class TestCheck:
    def test_check_requires_auth(self, client):
        resp = client.post("/v1/check", json={"text": "Some claim to verify here"})
        assert resp.status_code == 401

    def test_check_returns_verdict(self, client):
        resp = client.post(
            "/v1/check",
            json={"text": "EVM machines were hacked in the recent election claims viral post"},
            headers=HEADERS,
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["label"] in ("FAKE", "REAL", "UNVERIFIED")
        assert "confidence" in body
        assert "final_score" not in body   # public serializer enforced

    def test_check_text_too_short_422(self, client):
        resp = client.post("/v1/check", json={"text": "short"}, headers=HEADERS)
        assert resp.status_code == 422

    def test_check_punjabi_claim_gets_coverage_warning(self, client):
        resp = client.post(
            "/v1/check",
            json={"text": "ਕੀ ਇਹ ਖ਼ਬਰ ਸੱਚੀ ਹੈ ਕਿਰਪਾ ਕਰਕੇ ਜਾਂਚ ਕਰਨ ਵਿੱਚ ਮਦਦ ਕਰੋ"},
            headers=HEADERS,
        )
        assert resp.status_code == 200
        assert resp.json()["coverage_warning"] is not None

    def test_check_tamil_claim_gets_coverage_warning(self, client):
        resp = client.post(
            "/v1/check",
            json={
                "text": "கொரோனா தடுப்பூசி கருவுறுதலைத் தடுக்கிறது என்று வைரல் பதிவு கூறுகிறது"
            },
            headers=HEADERS,
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["language"] == "ta"
        assert body["coverage_warning"] is not None

    def test_check_marathi_claim_detected_as_marathi(self, client):
        resp = client.post(
            "/v1/check",
            json={
                "text": (
                    "मुंबईत उद्यापासून संपूर्ण लॉकडाउन लागू होणार असल्याचा दावा "
                    "सोशल मीडियावर व्हायरल होत आहे."
                ),
                "lang": "mr",
            },
            headers=HEADERS,
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["language"] == "mr"
        assert body["coverage_warning"] is not None


# ---------------------------------------------------------------------------
# Debug evaluation overrides (heuristic / threshold / strict) — unit tests
# ---------------------------------------------------------------------------

class TestCheckDebugOverrides:
    """The /v1/check debug overrides recompute the verdict from sub-scores."""

    def test_temporal_only_uses_temporal_score(self):
        from api.routes.check import _apply_debug_overrides

        result = make_result(label="FAKE", final_score=0.75)
        result.temporal_score = 0.1   # low spread → should flip to REAL
        result.source_score = 0.9
        result.content_score = 0.8

        out = _apply_debug_overrides(result, "TEMPORAL_ONLY", None, False)

        assert out.label == "REAL"
        assert out.final_score == 0.1

    def test_strict_source_uses_source_dominance(self):
        from api.routes.check import _apply_debug_overrides

        result = make_result(label="FAKE", final_score=0.75)
        result.temporal_score = 0.9
        result.source_score = 0.1
        result.content_score = 0.8

        out = _apply_debug_overrides(result, "STRICT_SOURCE", None, False)

        # 0.6*0.1 + 0.4*0.8 = 0.38 → above REAL_THRESHOLD (0.35) → UNVERIFIED
        assert out.label == "UNVERIFIED"
        assert out.final_score == round(0.6 * 0.1 + 0.4 * 0.8, 4)

    def test_threshold_override_can_flip_label(self):
        from api.routes.check import _apply_debug_overrides

        result = make_result(label="FAKE", final_score=0.65)
        result.temporal_score = 0.65
        result.source_score = 0.65
        result.content_score = 0.65

        # Production threshold is 0.60 → FAKE; an evaluator threshold of 0.90
        # no longer crosses → falls back to UNVERIFIED (above REAL_THRESHOLD).
        out = _apply_debug_overrides(result, None, 0.90, False)

        assert out.label == "UNVERIFIED"
        assert "threshold=0.9" in out.debug_explanation

    def test_strict_lowers_fake_threshold(self):
        from api.routes.check import _apply_debug_overrides

        result = make_result(label="REAL", final_score=0.50)
        result.temporal_score = 0.50
        result.source_score = 0.50
        result.content_score = 0.50

        # strict=true uses 0.45 → 0.50 now crosses → FAKE
        out = _apply_debug_overrides(result, None, None, True)

        assert out.label == "FAKE"
        assert "strict=true" in out.debug_explanation

    def test_default_fusion_keeps_final_score(self):
        from api.routes.check import _apply_debug_overrides

        result = make_result(label="FAKE", final_score=0.75)
        result.temporal_score = 0.9
        result.source_score = 0.9
        result.content_score = 0.9

        out = _apply_debug_overrides(result, "DEFAULT_FUSION", None, False)

        assert out.final_score == 0.75
        assert out.label == "FAKE"

    def test_ignored_without_debug(self, client):
        # Heuristic/threshold are evaluator tools — without debug they must not
        # affect the verdict or leak any breakdown.
        resp = client.post(
            "/v1/check",
            json={"text": "EVM machines were hacked in the recent election claims viral post"},
            headers=HEADERS,
            params={"heuristic": "TEMPORAL_ONLY", "threshold": "0.05"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "score_breakdown" not in body
        assert "DEBUG OVERRIDE" not in body.get("explanation", "")

    def test_strict_works_without_debug(self, client):
        # strict is a request-level mode for the live dashboard — no debug needed.
        resp = client.post(
            "/v1/check",
            json={"text": "EVM machines were hacked in the recent election claims viral post"},
            headers=HEADERS,
            params={"strict": "true"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "score_breakdown" not in body
        assert body["label"] in ("FAKE", "REAL", "UNVERIFIED")

    def test_debug_override_reported_in_breakdown(self, client):
        resp = client.post(
            "/v1/check",
            json={"text": "EVM machines were hacked in the recent election claims viral post"},
            headers=HEADERS,
            params={"debug": "true", "heuristic": "TEMPORAL_ONLY"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["score_breakdown"] is not None
        assert "DEBUG OVERRIDE" in body["score_breakdown"].get("debug_explanation", "")


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

class TestHealth:
    def test_health_unauthenticated(self, client):
        resp = client.get("/v1/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["api_version"] == "v1"


# ---------------------------------------------------------------------------
# Audit trail owner + /v1/stats auth regressions
# ---------------------------------------------------------------------------

class TestAuditOwner:
    def test_authenticated_request_logs_key_owner(self, client, caplog):
        import json
        import logging

        with caplog.at_level(logging.INFO, logger="audit"):
            resp = client.get("/v1/stories/top", headers=HEADERS)
        assert resp.status_code == 200
        records = [
            json.loads(record.getMessage())
            for record in caplog.records
            if record.name == "audit"
        ]
        owners = [
            record.get("api_key_owner")
            for record in records
            if record.get("path") == "/v1/stories/top"
        ]
        assert owners and owners[-1] == "master"


class TestStatsAuth:
    def test_stats_requires_api_key(self, client):
        resp = client.get("/v1/stats")
        assert resp.status_code == 401

    def test_stats_with_api_key(self, client, monkeypatch):
        from unittest.mock import AsyncMock

        import api.routes.stats as stats_routes

        monkeypatch.setattr(stats_routes._kb, "count", AsyncMock(return_value=7))
        resp = client.get("/v1/stats", headers=HEADERS)
        assert resp.status_code == 200
        assert resp.json()["kb_fact_check_count"] == 7
