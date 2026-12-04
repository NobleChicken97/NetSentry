"""
Virality research surface tests (K-4).

Covers: committed artifact presence, predictor round-trip, the honesty contract
(never a fake/real verdict), and the /v1/virality + /v1/virality/benchmark API.

The trained artifact is committed with the repo (models/trained/virality_logistic.joblib),
so these tests assume it exists. Re-train with `python scripts/train_virality_model.py`.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import api.middleware.auth as auth_mw
from api.main import app
from ml.temporal.virality import DEFAULT_MODEL_PATH, load_model, predict_virality

HEADERS = {"X-API-Key": "test-master-key"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(auth_mw, "API_MASTER_KEY", "test-master-key")
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def _cascade() -> list[dict]:
    """A small 5-post cascade: 1 root, 3 replies, 1 standalone quote."""
    stamp = "2026-01-01T00:00:{:02d}Z"
    return [
        {"timestamp": stamp.format(0), "user_id": "u1", "tweet_id": "t1", "text": "root"},
        {"timestamp": stamp.format(1), "user_id": "u2", "tweet_id": "t2", "in_reply_to_tweet_id": "t1"},
        {"timestamp": stamp.format(2), "user_id": "u3", "tweet_id": "t3", "in_reply_to_tweet_id": "t1"},
        {"timestamp": stamp.format(3), "user_id": "u4", "tweet_id": "t4", "in_reply_to_tweet_id": "t2"},
        {"timestamp": stamp.format(4), "user_id": "u5", "tweet_id": "t5", "mentions": ["u1"]},
    ]


# ---------------------------------------------------------------------------
# Artifact + predictor
# ---------------------------------------------------------------------------

def test_virality_artifact_is_committed():
    assert DEFAULT_MODEL_PATH.exists(), "virality artifact must ship with the repo"
    artifact = load_model()
    assert artifact["model_name"] == "logistic"
    assert artifact["feature_names"]
    assert artifact["models"], "artifact must contain at least one window model"


def test_predict_virality_round_trip():
    out = predict_virality(_cascade())
    assert out["virality_label"] in ("low", "medium", "high")
    assert set(out["probabilities"]) == {"low", "medium", "high"}
    assert abs(sum(out["probabilities"].values()) - 1.0) < 1e-6
    assert out["cascade_size"] == 5
    assert "not a truthfulness verdict" in out["disclaimer"]


def test_predict_virality_rejects_empty_cascade():
    with pytest.raises(ValueError):
        predict_virality([])


def test_predict_virality_rejects_unknown_window():
    with pytest.raises(ValueError):
        predict_virality(_cascade(), window_type="time", window_value=999999)


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

def test_forecast_requires_api_key(client):
    r = client.post("/v1/virality", json={"events": _cascade()})
    assert r.status_code == 401


def test_forecast_returns_virality_and_is_not_a_verdict(client):
    r = client.post("/v1/virality", json={"events": _cascade()}, headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["virality_label"] in ("low", "medium", "high")
    assert "probabilities" in body
    # Honesty contract: this surface must never expose a fake/real verdict.
    assert "label" not in body
    assert body.get("label") != "FAKE"


def test_forecast_rejects_empty_events(client):
    r = client.post("/v1/virality", json={"events": []}, headers=HEADERS)
    assert r.status_code == 422


def test_forecast_rejects_missing_timestamp(client):
    events = [{"user_id": "u1"}]
    r = client.post("/v1/virality", json={"events": events}, headers=HEADERS)
    assert r.status_code == 422


def test_benchmark_endpoint(client):
    r = client.get("/v1/virality/benchmark", headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["available"] is True
    assert body["api_version"] == "v1"
    assert "not a truthfulness verdict" in body["disclaimer"]


def test_benchmark_requires_api_key(client):
    r = client.get("/v1/virality/benchmark")
    assert r.status_code == 401
