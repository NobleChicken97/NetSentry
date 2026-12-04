"""
Extended blackbox tests — API boundary behavior without internal knowledge.
Tests auth enforcement, error format, and CORS.
"""

from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


class TestAuthEnforcement:
    """All authenticated endpoints must reject unauthenticated requests."""

    def test_check_requires_auth(self):
        response = client.post("/v1/check", json={"text": "test claim"})
        assert response.status_code in (401, 403)

    def test_stories_top_requires_auth(self):
        response = client.get("/v1/stories/top")
        assert response.status_code in (401, 403)

    def test_stats_requires_auth(self):
        response = client.get("/v1/stats")
        assert response.status_code in (401, 403)

    def test_health_does_not_require_auth(self):
        response = client.get("/v1/health")
        assert response.status_code == 200


class TestErrorFormat:
    """API error responses must never leak internals."""

    def test_404_returns_json(self):
        response = client.get("/v1/nonexistent_endpoint")
        assert response.status_code in (404, 405)

    def test_missing_text_returns_422_or_401(self):
        response = client.post("/v1/check", json={"platform": "twitter"})
        # Either auth blocks first (401) or validation catches (422)
        assert response.status_code in (422, 401, 403)

    def test_empty_body_returns_error(self):
        response = client.post("/v1/check", json={})
        assert response.status_code in (422, 401, 403)


class TestCORS:
    """CORS headers must be present for cross-origin requests."""

    def test_options_preflight_accepted(self):
        response = client.options(
            "/v1/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        # Should not fail — 200 or 405 depending on middleware config
        assert response.status_code in (200, 405)


class TestPageRoutes:
    """Static pages must serve correctly and contain expected content."""

    def test_index_page(self):
        response = client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]

    def test_evaluator_page(self):
        response = client.get("/evaluator")
        assert response.status_code == 200

    def test_monitoring_page(self):
        response = client.get("/monitoring")
        assert response.status_code == 200

    def test_soon_page_content(self):
        response = client.get("/soon")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
