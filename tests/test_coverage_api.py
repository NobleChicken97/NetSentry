"""Tests for the language-coverage monitor."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import api.middleware.auth as auth_mw
import api.routes.coverage as coverage_routes
from api.main import app


class FakeKnowledgeBase:
    async def count(self):
        return 24635


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(auth_mw, "API_MASTER_KEY", "test-master-key")
    report = {
        "models": {
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": {
                "by_language": {
                    "en": {"recall@1": 1.0},
                    "hi": {"recall@1": 1.0},
                    "ta": {"recall@1": 0.875},
                    "te": {"recall@1": 0.778},
                }
            },
            "intfloat/multilingual-e5-small": {
                "by_language": {
                    "en": {"recall@1": 1.0},
                    "hi": {"recall@1": 1.0},
                    "ta": {"recall@1": 1.0},
                    "te": {"recall@1": 1.0},
                }
            },
        }
    }
    path = tmp_path / "retrieval_report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(coverage_routes, "REPORT_PATH", path)
    monkeypatch.setattr(coverage_routes, "_kb", FakeKnowledgeBase())
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


HEADERS = {"X-API-Key": "test-master-key"}


def test_coverage_requires_key(client):
    response = client.get("/v1/coverage")
    assert response.status_code == 401


def test_coverage_combines_tiers_and_probe(client):
    response = client.get("/v1/coverage", headers=HEADERS)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["kb_count"] == 24635
    assert body["probe_available"] is True
    by_code = {item["code"]: item for item in body["languages"]}
    assert by_code["en"]["coverage"] == "strong"
    assert by_code["ta"]["coverage"] == "partial"
    assert by_code["ta"]["probe"]["MiniLM"] == 0.875
    assert by_code["ta"]["probe"]["e5-small"] == 1.0
    assert by_code["hi-Latn"]["probe"]["MiniLM"] == 1.0
