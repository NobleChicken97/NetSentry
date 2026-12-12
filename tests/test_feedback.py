"""Tests for the analyst feedback loop (Phase 1)."""

from __future__ import annotations

from collections import Counter

import pytest
from fastapi.testclient import TestClient

import api.middleware.auth as auth_mw
import api.routes.feedback as feedback_routes
from api.main import app


class FakeFeedbackStore:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    async def save_feedback(self, payload: dict) -> int:
        self.rows.append(payload)
        return len(self.rows)

    async def feedback_stats(self) -> dict:
        return {
            "total": len(self.rows),
            "by_analyst_label": dict(Counter(r["analyst_label"] for r in self.rows)),
            "by_machine_label": dict(Counter(r["machine_label"] for r in self.rows)),
            "by_language": dict(Counter(r.get("language") for r in self.rows)),
        }

    async def get_feedback(self, limit: int = 1000) -> list[dict]:
        return [dict(row) for row in self.rows[-limit:]]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(auth_mw, "API_MASTER_KEY", "test-master-key")
    monkeypatch.setattr(feedback_routes, "shared_store", FakeFeedbackStore())
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


HEADERS = {"X-API-Key": "test-master-key"}

PAYLOAD = {
    "claim_id": "abc123def4567890",
    "headline": "A viral post claims the RBI has demonetised 2000 rupee notes.",
    "machine_label": "UNVERIFIED",
    "analyst_label": "REAL",
    "confidence": 4,
    "language": "en",
    "evidence_opened": ["fc-1", "fc-2"],
    "seconds": 42,
    "comment": "Two independent outlets confirm the note withdrawal, but not demonetisation.",
    "analyst_id": "analyst-1",
}


def test_feedback_requires_key(client):
    response = client.post("/v1/feedback", json=PAYLOAD)
    assert response.status_code == 401


def test_feedback_records_and_aggregates(client):
    response = client.post("/v1/feedback", json=PAYLOAD, headers=HEADERS)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "recorded"
    assert body["id"] == 1

    stats = client.get("/v1/feedback/stats", headers=HEADERS)
    assert stats.status_code == 200, stats.text
    data = stats.json()
    assert data["total"] == 1
    assert data["by_analyst_label"]["REAL"] == 1
    assert data["by_machine_label"]["UNVERIFIED"] == 1
    assert data["by_language"]["en"] == 1


def test_feedback_rejects_unknown_label(client):
    bad = dict(PAYLOAD, analyst_label="MAYBE")
    response = client.post("/v1/feedback", json=bad, headers=HEADERS)
    assert response.status_code == 422


def test_feedback_export(client):
    client.post("/v1/feedback", json=PAYLOAD, headers=HEADERS)
    response = client.get("/v1/feedback/export?limit=10", headers=HEADERS)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["count"] == 1
    row = body["rows"][0]
    assert row["claim_id"] == PAYLOAD["claim_id"]
    assert row["analyst_label"] == "REAL"
    assert "fc-1" in row["evidence_opened"]
