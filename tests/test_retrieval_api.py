"""Tests for the retrieval monitoring endpoint."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import api.middleware.auth as auth_mw
import api.routes.retrieval as retrieval_routes
from api.main import app


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(auth_mw, "API_MASTER_KEY", "test-master-key")
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


HEADERS = {"X-API-Key": "test-master-key"}


def test_retrieval_report_requires_key(client):
    response = client.get("/v1/retrieval/report")
    assert response.status_code == 401


def test_retrieval_report_missing_returns_404(client, monkeypatch, tmp_path):
    monkeypatch.setattr(retrieval_routes, "REPORT_PATH", tmp_path / "missing.json")
    response = client.get("/v1/retrieval/report", headers=HEADERS)
    assert response.status_code == 404


def test_retrieval_report_returns_json(client, monkeypatch, tmp_path):
    report = {
        "n_queries": 236,
        "n_candidates": 50,
        "models": {
            "MiniLM": {"overall": {"recall@1": 0.975}},
            "e5-small": {"overall": {"recall@1": 1.0}},
        },
    }
    path = tmp_path / "retrieval_report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(retrieval_routes, "REPORT_PATH", path)

    response = client.get("/v1/retrieval/report", headers=HEADERS)
    assert response.status_code == 200, response.text
    assert response.json()["n_queries"] == 236
    assert response.json()["models"]["e5-small"]["overall"]["recall@1"] == 1.0
