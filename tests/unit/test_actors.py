"""
Unit tests for actors module — coordination detection (cluster, traces, detector, adapters).
"""

from actors import cluster as actor_cluster
from actors import traces as actor_traces
from actors import detector as actor_detector
from actors import adapters as actor_adapters


class TestActorsCluster:
    def test_module_importable(self):
        assert actor_cluster is not None

    def test_has_clustering_function(self):
        public_attrs = [a for a in dir(actor_cluster) if not a.startswith("_")]
        assert len(public_attrs) > 0


class TestActorsTraces:
    def test_module_importable(self):
        assert actor_traces is not None

    def test_has_trace_functions(self):
        public_attrs = [a for a in dir(actor_traces) if not a.startswith("_")]
        assert len(public_attrs) > 0


class TestActorsDetector:
    def test_module_importable(self):
        assert actor_detector is not None


class TestActorsAdapters:
    def test_module_importable(self):
        assert actor_adapters is not None

    def test_has_adapter_functions(self):
        public_attrs = [a for a in dir(actor_adapters) if not a.startswith("_")]
        assert len(public_attrs) > 0
