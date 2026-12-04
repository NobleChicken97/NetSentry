import pytest
from unittest.mock import patch
from datetime import datetime, timezone, timedelta
from pipeline import get_result, get_top_n, recheck_pending, store
from models.detector import DetectionResult

@pytest.mark.asyncio
async def test_get_result_and_top_n():
    # Setup
    await store.connect()

    # Check they don't crash
    res = await get_result("non_existent_cluster")
    assert res is None

    top = await get_top_n(5)
    assert isinstance(top, list)

    await store.close()

@pytest.mark.asyncio
async def test_recheck_pending_timeout():
    # Setup mock store pending return
    cluster_id = "test_cluster_timeout"
    old_time = datetime.now(timezone.utc) - timedelta(hours=3)

    result = DetectionResult(
        cluster_id=cluster_id,
        headline="Test timeout",
        content_score=0.5,
        temporal_score=0.5,
        source_score=0.5,
        cross_source_score=0.5,
        final_score=0.5,
        label="FAKE",
        confidence=0.5,
        explanation="Test",
        source_breakdown=[],
        topic_tags=[],
    )
    result.awaiting_tier1_confirmation = True

    with (
        patch("pipeline.store.get_pending_recheck", return_value=[(result, old_time)]),
        patch("pipeline.store.save_result") as mock_save,
    ):
        await recheck_pending()

        mock_save.assert_called_once()
        saved_result, _ = mock_save.call_args[0]
        assert saved_result.label == "UNVERIFIED"
        assert saved_result.awaiting_tier1_confirmation is False
        assert "timed out after 2h" in saved_result.explanation
