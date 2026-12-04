"""
Unit tests for graph.builder and graph.adapters modules.
"""

from graph import builder, adapters


class TestGraphBuilder:
    def test_module_has_build_function(self):
        assert hasattr(builder, "build_temporal_graph")

    def test_builder_handles_empty_edges(self):
        """Builder should not crash on empty edge lists."""
        result = builder.build_temporal_graph({})
        assert result is not None


class TestGraphAdapters:
    def test_module_importable(self):
        assert adapters is not None

    def test_adapter_has_expected_functions(self):
        # At minimum, should have some conversion functions
        public_attrs = [a for a in dir(adapters) if not a.startswith("_")]
        assert len(public_attrs) > 0
