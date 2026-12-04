"""
Expanded smoke tests for the India Fake News Detection Platform.
Verifies environment sanity, all page routes, static assets, and module imports.
"""

import importlib
import pytest
from fastapi.testclient import TestClient

from api.main import app
from db.postgres_store import shared_store
from db.redis_cache import RedisCache

client = TestClient(app)


# ---------------------------------------------------------------------------
# Health & API basics
# ---------------------------------------------------------------------------

def test_api_health_check_responds_200():
    response = client.get("/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["api_version"] == "v1"
    assert "postgres" in data
    assert "redis" in data


def test_health_returns_valid_dependency_statuses():
    data = client.get("/v1/health").json()
    assert data["postgres"] in ("up", "degraded")
    assert data["redis"] in ("up", "degraded")


def test_openapi_docs_accessible():
    response = client.get("/docs")
    assert response.status_code == 200


def test_openapi_json_schema_accessible():
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert "paths" in schema
    assert "/v1/health" in schema["paths"]


# ---------------------------------------------------------------------------
# HTML page routes
# ---------------------------------------------------------------------------

def test_index_page_serves_html():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_evaluator_page_serves_html():
    response = client.get("/evaluator")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_monitoring_page_serves_html():
    response = client.get("/monitoring")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_soon_page_serves_html():
    response = client.get("/soon")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


# ---------------------------------------------------------------------------
# Module import smoke tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("module_name", [
    "config.settings",
    "config.sources",
    "core.deduplicator",
    "nlp.language_detector",
    "nlp.multilingual_embedder",
    "models.detector",
    "api.main",
    "api.serializers",
    "db.models",
    "db.postgres_store",
    "db.redis_cache",
    "graph.builder",
    "graph.adapters",
    "actors.cluster",
    "actors.traces",
    "actors.detector",
    "actors.adapters",
    "sources.fetcher",
    "rag.knowledge_base",
    "rag.rag_scorer",
    "rag.ingester",
    "pipeline",
])
def test_module_importable(module_name):
    """Every core module must import without crashing."""
    mod = importlib.import_module(module_name)
    assert mod is not None


# ---------------------------------------------------------------------------
# Infrastructure sanity
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_infrastructure_sanity():
    await shared_store.connect()
    assert shared_store.available in (True, False)
    cache = RedisCache()
    await cache.connect()
    assert cache.available in (True, False)
    await shared_store.close()
    await cache.close()
