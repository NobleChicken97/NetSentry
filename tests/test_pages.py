"""
Static-page tests — every FastAPI-served frontend page must respond.
Covers the three redesigned pages (/, /evaluator, /monitoring) plus the
placeholder page (/soon) used by not-yet-implemented buttons.

No backends needed: pages are served as static files from web/.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

PAGES = [
    ("/", "index.html"),
    ("/evaluator", "evaluator.html"),
    ("/monitoring", "monitoring.html"),
    ("/soon", "soon.html"),
]


class TestStaticPages:
    def test_all_pages_serve_html(self):
        for path, _expected_file in PAGES:
            resp = client.get(path)
            assert resp.status_code == 200, f"{path} returned {resp.status_code}"
            assert resp.headers["content-type"].startswith("text/html"), path
            assert resp.text.strip(), f"{path} returned empty body"

    def test_soon_page_has_placeholder_copy(self):
        resp = client.get("/soon")
        assert resp.status_code == 200
        assert "Way too eager for our product?" in resp.text
        assert "active development" in resp.text

    def test_unknown_page_404(self):
        resp = client.get("/definitely-not-a-page")
        assert resp.status_code == 404

    def test_frontend_assets_are_served(self):
        assets = {
            "/assets/js/main.js": "javascript",
            "/assets/js/tailwind-config.js": "javascript",
            "/assets/css/style.css": "css",
            "/assets/images/logo-mark.svg": "svg",
        }
        for path, expected_kind in assets.items():
            response = client.get(path)
            assert response.status_code == 200, path
            assert expected_kind in response.headers["content-type"], path
            assert response.content, path

    def test_robots_txt_served(self):
        resp = client.get("/robots.txt")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/plain")
        for agent in (
            "ClaudeBot",
            "Claude-Web",
            "Claude-User",
            "Claude-SearchBot",
            "anthropic-ai",
        ):
            assert f"User-agent: {agent}" in resp.text
