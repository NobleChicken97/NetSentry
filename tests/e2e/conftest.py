"""Shared fixtures for the NetSentry 4-tier opaque-box E2E test suite.

Guarantees:
  - Zero network calls: HF_HUB_OFFLINE=1, GROQ_API_KEY="", deterministic SHA-256
    token/char-ngram unit-vector embedder overriding tests/conftest.py's mock_embedder.
  - Complete per-test isolation of process-wide singletons (pipeline caches,
    shared_store in-memory mirrors, story route backends, auth master key).
  - Clean in-memory boundary doubles for Redis sliding-window rate limits and
    Qdrant/Groq when explicitly enabled by RAG/auth/rate-limit tests.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
import api.middleware.auth as auth_mw
import api.middleware.ratelimit as ratelimit_mw
import api.routes.stories as stories_routes
import pipeline as pipeline_module
from db.postgres_store import shared_store
from sources.fetcher import NewsItem

REPO_ROOT = Path(__file__).resolve().parents[2]
E2E_MASTER_KEY = "e2e-master-key-2026"
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def deterministic_embed(texts: list[str], dim: int = 384) -> list[list[float]]:
    """Deterministic, zero-mean SHA-256 CountSketch unit vectors.

    Produces identical vectors for identical strings, high cosine similarity
    (>= 0.72) for close same-language paraphrases, and near-zero cosine
    similarity across unrelated texts or distinct Indian scripts.
    """
    if not texts:
        return []

    vectors: list[list[float]] = []
    for text in texts:
        vec = [0.0] * dim
        normed = text.strip().lower()
        tokens = _TOKEN_RE.findall(normed)
        for tok in tokens:
            digest = hashlib.sha256(f"tok:{tok}".encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) else -1.0
            vec[idx] += 2.0 * sign

        compact = re.sub(r"\s+", " ", normed)
        for i in range(max(0, len(compact) - 2)):
            gram = compact[i : i + 3]
            digest = hashlib.sha256(f"ng:{gram}".encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) else -1.0
            vec[idx] += 1.0 * sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        vectors.append(vec)
    return vectors


class FakeAsyncRedis:
    """Minimal async Redis client double supporting get/set/incr/expire/ping."""

    def __init__(self) -> None:
        self._data: dict[str, str] = {}
        self._expires: dict[str, float] = {}

    async def ping(self) -> bool:
        return True

    async def get(self, key: str) -> Optional[str]:
        exp = self._expires.get(key)
        if exp is not None and time.monotonic() > exp:
            self._data.pop(key, None)
            self._expires.pop(key, None)
            return None
        return self._data.get(key)

    async def set(self, key: str, value: str, ex: Optional[int] = None) -> bool:
        self._data[key] = value
        if ex is not None:
            self._expires[key] = time.monotonic() + ex
        return True

    async def incr(self, key: str) -> int:
        cur = int(self._data.get(key, "0")) + 1
        self._data[key] = str(cur)
        return cur

    async def expire(self, key: str, seconds: int) -> bool:
        self._expires[key] = time.monotonic() + seconds
        return True

    async def aclose(self) -> None:
        return None


class FakeSessionContext:
    """Async context manager yielding a minimal SQLAlchemy-like session."""

    def __init__(self, rows: dict[tuple[type, Any], Any]) -> None:
        self._rows = rows

    async def __aenter__(self) -> FakeSessionContext:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        return None

    async def get(self, model_cls: type, pk: Any) -> Any:
        return self._rows.get((model_cls, pk))


class FakeKeyStore:
    """Minimal PostgresStore double for ApiKeyRow auth tests."""

    def __init__(self, rows: Optional[dict[tuple[type, Any], Any]] = None) -> None:
        self.available = True
        self._rows = rows or {}

    def _session_factory(self) -> FakeSessionContext:
        return FakeSessionContext(self._rows)


def make_news_item(
    title: str = "Test headline for verification",
    content: str = "Test body content for verification pipeline.",
    source_key: str = "the_hindu",
    source_name: str = "The Hindu",
    source_credibility: float = 0.92,
    source_tier: int = 1,
    language: str = "en",
    rag_language_coverage: str = "strong",
    label: Optional[str] = None,
    spread_count: int = 0,
    spread_timestamps: Optional[list[datetime]] = None,
    url: Optional[str] = None,
) -> NewsItem:
    item_url = url or f"https://example.com/{hashlib.sha256(title.encode()).hexdigest()[:8]}"
    return NewsItem(
        id=hashlib.sha256(f"{source_key}:{item_url}:{title}".encode()).hexdigest()[:16],
        title=title,
        content=content,
        url=item_url,
        source_key=source_key,
        source_name=source_name,
        source_credibility=source_credibility,
        source_tier=source_tier,
        published_at=datetime.now(timezone.utc),
        language=language,
        rag_language_coverage=rag_language_coverage,
        label=label,
        spread_count=spread_count,
        spread_timestamps=spread_timestamps or [],
    )


@pytest.fixture(autouse=True)
def mock_embedder(monkeypatch):
    """Override root tests/conftest.py mock_embedder with offline SHA-256 stub."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setattr("rag.rag_scorer.GROQ_API_KEY", None)
    monkeypatch.setattr("rag.ingester.GROQ_API_KEY", None)
    # Disable Qdrant HTTP calls in default offline tests while keeping
    # pipeline.RAG_ENABLED=True so /v1/check cluster matching stays active.
    monkeypatch.setattr("rag.rag_scorer.RAG_ENABLED", False)

    async def _fake_embed(texts: list[str]) -> list[list[float]]:
        return deterministic_embed(texts)

    monkeypatch.setattr("nlp.multilingual_embedder.embed_texts", _fake_embed)
    monkeypatch.setattr("core.deduplicator.embed_texts", _fake_embed)
    monkeypatch.setattr("nlp.multilingual_embedder._model_instance", MagicMock())
    return _fake_embed


@pytest.fixture(autouse=True)
def isolate_state(monkeypatch):
    """Reset all process-wide mutable singletons before and after each test."""
    def _reset() -> None:
        pipeline_module._cluster_items.clear()
        pipeline_module._cluster_centroids.clear()
        shared_store._mem_results.clear()
        shared_store._mem_pending.clear()
        shared_store._available = False
        stories_routes.set_backends(shared_store, None)
        auth_mw.set_store(shared_store)
        ratelimit_mw.set_cache(None)
        pipeline_module.detector._content._rag = None

    _reset()
    monkeypatch.setattr(auth_mw, "API_MASTER_KEY", E2E_MASTER_KEY)
    yield
    _reset()


@pytest.fixture
def auth_headers() -> dict[str, str]:
    return {"X-API-Key": E2E_MASTER_KEY}


@pytest.fixture
def e2e_client(monkeypatch):
    """TestClient(app) with fast offline degraded Postgres/Redis startup."""
    async def _offline_store_connect() -> bool:
        shared_store._available = False
        return False

    async def _offline_cache_connect() -> bool:
        api_main.cache._available = False
        return False

    monkeypatch.setattr(api_main.store, "connect", _offline_store_connect)
    monkeypatch.setattr(api_main.cache, "connect", _offline_cache_connect)

    with TestClient(api_main.app, raise_server_exceptions=False) as client:
        stories_routes.set_backends(shared_store, None)
        auth_mw.set_store(shared_store)
        ratelimit_mw.set_cache(None)
        yield client
