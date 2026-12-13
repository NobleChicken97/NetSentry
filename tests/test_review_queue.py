"""Tests for the uncertainty-ranked review queue."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import api.middleware.auth as auth_mw
import api.routes.review as review_routes
from api.main import app
from models.detector import DetectionResult


def _result(
    cluster_id: str,
    label: str,
    confidence: float,
    coverage: str,
    awaiting: bool = False,
) -> DetectionResult:
    return DetectionResult(
        cluster_id=cluster_id,
        headline=f"Headline {cluster_id}",
        content_score=0.5,
        temporal_score=0.2,
        source_score=0.4,
        cross_source_score=0.1,
        final_score=0.5,
        label=label,
        confidence=confidence,
        explanation="Test explanation.",
        source_breakdown=[],
        rag_language_coverage=coverage,
        awaiting_tier1_confirmation=awaiting,
    )


class FakeStore:
    available = True

    def __init__(self, results):
        self._results = results

    async def get_top_n(self, n=100, language=None):
        return list(self._results)[:n]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(auth_mw, "API_MASTER_KEY", "test-master-key")
    results = [
        _result("routine", "FAKE", 0.9, "strong"),
        _result("weak-telugu", "UNVERIFIED", 0.1, "weak"),
        _result("partial-tamil", "UNVERIFIED", 0.3, "partial", awaiting=True),
    ]
    with TestClient(app, raise_server_exceptions=False) as c:
        review_routes.set_store(FakeStore(results))
        yield c


HEADERS = {"X-API-Key": "test-master-key"}


def test_review_queue_requires_key(client):
    response = client.get("/v1/review/queue")
    assert response.status_code == 401


def test_review_queue_ranks_uncertain_weak_language_first(client):
    response = client.get("/v1/review/queue?limit=10", headers=HEADERS)
    assert response.status_code == 200, response.text
    stories = response.json()["stories"]
    assert [story["id"] for story in stories][0] == "weak-telugu"
    assert stories[0]["review_priority"] > stories[-1]["review_priority"]
    assert "weak language coverage" in stories[0]["review_reason"]
    assert stories[-1]["review_priority"] < 0.2


def test_review_queue_respects_limit(client):
    response = client.get("/v1/review/queue?limit=1", headers=HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 1
    assert len(body["stories"]) == 1
