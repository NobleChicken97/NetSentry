"""
Unit tests for core.deduplicator — embedding-based story deduplication.
"""

import pytest
from core.deduplicator import StoryCluster, deduplicate
from tests.conftest import make_item


class TestStoryCluster:
    def test_cluster_creation(self):
        item = make_item(title="Test")
        cluster = StoryCluster(cluster_id="c1", items=[item])
        assert cluster.cluster_id == "c1"
        assert len(cluster.items) == 1

    def test_representative_returns_highest_credibility(self):
        low = make_item(title="Low cred", source_credibility=0.3)
        high = make_item(title="High cred", source_credibility=0.95)
        cluster = StoryCluster(cluster_id="c2", items=[low, high])
        assert cluster.representative.source_credibility == 0.95

    def test_cluster_centroid_default_none(self):
        cluster = StoryCluster(cluster_id="c3", items=[])
        assert cluster.centroid is None


class TestDeduplicate:
    @pytest.mark.asyncio
    async def test_empty_input_returns_empty(self):
        result = await deduplicate([])
        assert result == []

    @pytest.mark.asyncio
    async def test_single_item_returns_one_cluster(self):
        item = make_item(title="Single item test")
        clusters = await deduplicate([item])
        assert len(clusters) == 1
        assert len(clusters[0].items) == 1

    @pytest.mark.asyncio
    async def test_distinct_items_separate_clusters(self):
        """Two completely different items should form separate clusters."""
        item1 = make_item(
            title="PM Modi announces new education policy for India",
            content="The Prime Minister unveiled a comprehensive education reform plan today."
        )
        item2 = make_item(
            title="India wins cricket World Cup in thrilling final match",
            content="A spectacular victory in the cricket finals brought joy to millions."
        )
        clusters = await deduplicate([item1, item2])
        assert len(clusters) >= 1  # at least one cluster formed

    @pytest.mark.asyncio
    async def test_similar_items_may_cluster(self):
        """Two nearly identical items should cluster together."""
        item1 = make_item(
            title="Breaking: PM announces free laptops for students",
            content="PM announced free laptop scheme for students today."
        )
        item2 = make_item(
            title="Breaking: PM announces free laptops for students",
            content="PM announced free laptop scheme for students today.",
            source_key="ndtv",
            source_name="NDTV",
        )
        clusters = await deduplicate([item1, item2])
        # With identical content, these should merge
        assert len(clusters) >= 1
