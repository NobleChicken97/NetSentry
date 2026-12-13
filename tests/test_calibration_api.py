"""Tests for the calibration monitoring endpoint."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import api.middleware.auth as auth_mw
import api.routes.calibration as calibration_routes
from api.main import app


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(auth_mw, "API_MASTER_KEY", "test-master-key")
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


HEADERS = {"X-API-Key": "test-master-key"}


def test_calibration_report_requires_key(client):
    response = client.get("/v1/calibration/report")
    assert response.status_code == 401


def test_calibration_report_missing_returns_404(client, monkeypatch, tmp_path):
    monkeypatch.setattr(calibration_routes, "REPORT_PATH", tmp_path / "missing.json")
    response = client.get("/v1/calibration/report", headers=HEADERS)
    assert response.status_code == 404


def test_calibration_report_returns_json(client, monkeypatch, tmp_path):
    report = {
        "n": 50,
        "ece": 0.251,
        "brier": 0.371,
        "aurc": 0.073,
        "conformal_coverage": 0.92,
        "mean_set_size": 1.68,
        "abstain_rate": 0.46,
    }
    path = tmp_path / "calibration_report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(calibration_routes, "REPORT_PATH", path)

    response = client.get("/v1/calibration/report", headers=HEADERS)
    assert response.status_code == 200, response.text
    assert response.json()["ece"] == 0.251
    assert response.json()["n"] == 50


def test_content_calibration_missing_returns_404(client, monkeypatch, tmp_path):
    monkeypatch.setattr(
        calibration_routes, "CONTENT_REPORT_PATH", tmp_path / "missing.json"
    )
    response = client.get("/v1/calibration/content", headers=HEADERS)
    assert response.status_code == 404


def test_content_calibration_returns_json(client, monkeypatch, tmp_path):
    report = {"n": 8077, "ece": 0.030, "conformal_coverage": 0.943}
    path = tmp_path / "content_calibration_report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(calibration_routes, "CONTENT_REPORT_PATH", path)

    response = client.get("/v1/calibration/content", headers=HEADERS)
    assert response.status_code == 200, response.text
    assert response.json()["n"] == 8077
    assert response.json()["ece"] == 0.030


def test_fusion_calibration_missing_returns_404(client, monkeypatch, tmp_path):
    monkeypatch.setattr(
        calibration_routes, "FUSION_REPORT_PATH", tmp_path / "missing.json"
    )
    response = client.get("/v1/calibration/fusion", headers=HEADERS)
    assert response.status_code == 404


def test_fusion_calibration_returns_json(client, monkeypatch, tmp_path):
    report = {"n": 194, "ece": 0.086, "groups": 40, "folds": 5}
    path = tmp_path / "fusion_calibration_report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(calibration_routes, "FUSION_REPORT_PATH", path)

    response = client.get("/v1/calibration/fusion", headers=HEADERS)
    assert response.status_code == 200, response.text
    assert response.json()["n"] == 194
    assert response.json()["ece"] == 0.086
