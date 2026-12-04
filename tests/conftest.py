"""
Shared pytest fixtures for the India Fake News Detection Platform test suite.
All external services (Qdrant, Neo4j, Postgres, Groq, Twitter) are mocked —
tests must pass without network access.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional
from unittest.mock import MagicMock

import pytest

from sources.fetcher import NewsItem


# ---------------------------------------------------------------------------
# Sample NewsItem factory
# ---------------------------------------------------------------------------

def make_item(
    title: str = "Test headline",
    content: str = "Test content",
    source_key: str = "the_hindu",
    source_name: str = "The Hindu",
    source_credibility: float = 0.92,
    source_tier: int = 1,
    language: str = "en",
    rag_language_coverage: str = "strong",
    label: Optional[str] = None,
    spread_count: int = 0,
) -> NewsItem:
    import hashlib
    url = f"https://example.com/{hashlib.sha256(title.encode()).hexdigest()[:8]}"
    return NewsItem(
        id=hashlib.sha256(f"{source_key}:{url}".encode()).hexdigest()[:16],
        title=title,
        content=content,
        url=url,
        source_key=source_key,
        source_name=source_name,
        source_credibility=source_credibility,
        source_tier=source_tier,
        published_at=datetime.now(timezone.utc),
        language=language,
        rag_language_coverage=rag_language_coverage,
        label=label,
        spread_count=spread_count,
    )


@pytest.fixture
def sample_item():
    return make_item()


@pytest.fixture
def hindi_item():
    return make_item(
        title="चुनाव में धांधली हो रही है",
        content="मतदान केंद्रों पर गड़बड़ी की खबर आ रही है।",
        source_key="dainik_bhaskar",
        source_name="Dainik Bhaskar",
        source_credibility=0.65,
        source_tier=2,
        language="hi",
        rag_language_coverage="strong",
    )


@pytest.fixture
def weak_coverage_item():
    return make_item(
        title="ਕਰਫ਼ਿਊ ਲਾਗੂ",
        content="ਰਾਜ ਵਿੱਚ ਕਰਫ਼ਿਊ ਦਾ ਹੁਕਮ ਜਾਰੀ ਕੀਤਾ ਗਿਆ ਹੈ।",
        source_key="unknown_punjabi",
        source_name="Unknown Punjabi Source",
        source_credibility=0.60,
        source_tier=2,
        language="pa",
        rag_language_coverage="weak",
    )


@pytest.fixture
def fake_item():
    return make_item(
        title="BREAKING: Celebrity DEAD!! Share this now!!!",
        content="Actor confirmed dead in suspicious circumstances URGENT!!!",
        source_key="unverified_twitter",
        source_name="Unverified Twitter",
        source_credibility=0.30,
        source_tier=3,
        language="en",
        rag_language_coverage="strong",
        spread_count=5000,
        label="fake",
    )


@pytest.fixture
def tier0_fake_item():
    return make_item(
        title="Viral claim about EVM hacking is false",
        content="AltNews investigation finds the claim is fabricated.",
        source_key="altnews_en",
        source_name="AltNews",
        source_credibility=0.97,
        source_tier=0,
        language="en",
        rag_language_coverage="strong",
        label="fake",
    )


@pytest.fixture
def tier0_real_item():
    return make_item(
        title="Supreme Court verdict on electoral bonds is real",
        content="AltNews confirms the Supreme Court ruling is genuine.",
        source_key="altnews_en",
        source_name="AltNews",
        source_credibility=0.97,
        source_tier=0,
        language="en",
        rag_language_coverage="strong",
        label="real",
    )


# ---------------------------------------------------------------------------
# Mock embedding model (no network, deterministic)
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def mock_embedder(monkeypatch):
    """Replace embed_texts with a deterministic stub that returns unit vectors."""
    import numpy as np

    async def fake_embed(texts):
        # normal(0, 1), not uniform[0,1) — uniform vectors are all-positive and
        # cluster in the same hyperoctant, giving spuriously high cosine
        # similarity between any two unrelated texts. Zero-mean vectors
        # correctly emulate real embeddings: independent texts land near 0
        # similarity, matching production behavior.
        return [
            np.random.default_rng(hash(t) % (2**32)).normal(0, 1, 384).tolist()
            for t in texts
        ]

    monkeypatch.setattr("nlp.multilingual_embedder.embed_texts", fake_embed)
    # core.deduplicator imports embed_texts by name — patch its reference too
    monkeypatch.setattr("core.deduplicator.embed_texts", fake_embed)
    monkeypatch.setattr("nlp.multilingual_embedder._model_instance", MagicMock())
    return fake_embed
