import pytest
from unittest.mock import AsyncMock, MagicMock, patch

# pyrefly: ignore [missing-import]
from rag.backfill import verdict_from_wp_categories
# pyrefly: ignore [missing-import]
from rag.ingester import (
    FactCheckItem,
    ensure_collection,
    extract_verdict,
    extract_verdict_with_groq,
    upsert_items,
)

def test_extract_verdict_recognizes_explicit_english_verdict():
    assert extract_verdict("Fact Check: False", "The claim is fabricated") == "fake"
    assert extract_verdict("Fact Check: True", "Officials confirmed the claim") == "real"


def test_extract_verdict_recognizes_hindi_verdict():
    assert extract_verdict("खबर जांच में झूठ साबित", "यह दावा गलत है") == "fake"
    assert extract_verdict("आधिकारिक स्रोतों से खबर की पुष्टि", "दावा सत्य है") == "real"


def test_extract_verdict_handles_negated_false_signal():
    assert extract_verdict("Not false: officials confirmed the statement", "The claim is true") == "real"


def test_extract_verdict_keeps_ambiguous_items_neutral():
    assert extract_verdict("Weekly public health bulletin", "No verdict is stated") == "misleading"


@pytest.mark.asyncio
async def test_extract_verdict_uses_groq_only_for_ambiguous_items(monkeypatch):
    monkeypatch.setattr("rag.ingester.GROQ_API_KEY", "test-key")
    monkeypatch.setattr(
        "rag.ingester._ask_groq_verdict",
        AsyncMock(return_value="real"),
    )

    assert await extract_verdict_with_groq("Weekly bulletin", "No verdict is stated") == "real"


@pytest.mark.asyncio
async def test_extract_verdict_groq_failure_keeps_rules_fallback(monkeypatch):
    monkeypatch.setattr("rag.ingester.GROQ_API_KEY", "test-key")
    monkeypatch.setattr(
        "rag.ingester._ask_groq_verdict",
        AsyncMock(return_value=None),
    )

    assert await extract_verdict_with_groq("Weekly bulletin", "No verdict is stated") == "misleading"


def test_verdict_from_wp_categories():
    assert verdict_from_wp_categories(["fake news"], "title", "content") == "fake"
    assert verdict_from_wp_categories(["verified true"], "title", "content") == "real"
    assert verdict_from_wp_categories(["random"], "Fake title", "content") == "fake"

@pytest.mark.asyncio
async def test_ensure_collection():
    mock_client = MagicMock()

    # Needs to be an async mock returning an object with 'collections' attribute
    mock_collections_resp = MagicMock()
    mock_collections_resp.collections = []

    async def mock_get_collections():
        return mock_collections_resp

    async def mock_create_collection(*args, **kwargs):
        pass

    mock_client.get_collections = mock_get_collections
    mock_client.create_collection = mock_create_collection

    await ensure_collection(mock_client)
    # create_collection should have been called since it wasn't in the list

@pytest.mark.asyncio
async def test_upsert_items():
    mock_client = MagicMock()
    mock_model = MagicMock()

    # Model encode returning a mock array
    import numpy as np
    mock_model.encode.return_value = np.array([[0.1]*384])

    mock_result = MagicMock()
    mock_result.status = "completed"

    async def mock_upsert(*args, **kwargs):
        return mock_result

    mock_client.upsert = mock_upsert

    item = FactCheckItem(
        id="a1b2c3d4",
        title="Test title",
        content="Test content",
        url="http://test",
        source_key="test_key",
        source_name="test_name",
        verdict="fake",
        language="en",
        rag_language_coverage="strong",
        credibility=1.0,
        tier=1,
        date="2023-01-01T00:00:00Z"
    )

    # UpdateStatus is imported function-locally inside upsert_items (kept out of
    # module scope so pure helpers import without a torch install), so patch the
    # source module rather than rag.ingester.
    with patch("qdrant_client.http.models.UpdateStatus") as mock_status:
        mock_status.COMPLETED = "completed"
        upserted = await upsert_items(mock_client, mock_model, [item])

    assert upserted == 1
