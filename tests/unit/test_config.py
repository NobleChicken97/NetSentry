"""
Unit tests for config.settings and config.sources modules.
Validates that all settings load correctly, score weights sum to 1.0,
and source registry entries have valid fields.
"""

import pytest
from config import settings
from config.sources import (
    TIER0_SOURCES,
    ALL_SOURCES,
    SOURCE_REGISTRY,
    get_source,
    is_tier0_override_eligible,
)


class TestSettings:
    def test_settings_module_loads(self):
        assert hasattr(settings, "DATABASE_URL")
        assert hasattr(settings, "REDIS_URL")
        assert hasattr(settings, "QDRANT_URL")

    def test_score_weights_sum_to_one(self):
        total = (
            settings.WEIGHT_CONTENT
            + settings.WEIGHT_TEMPORAL
            + settings.WEIGHT_SOURCE
            + settings.WEIGHT_CROSS_SOURCE
        )
        assert abs(total - 1.0) < 1e-9

    def test_each_weight_is_positive(self):
        for w in [
            settings.WEIGHT_CONTENT,
            settings.WEIGHT_TEMPORAL,
            settings.WEIGHT_SOURCE,
            settings.WEIGHT_CROSS_SOURCE,
        ]:
            assert 0.0 < w <= 1.0

    def test_embedding_model_set(self):
        assert settings.EMBEDDING_MODEL
        assert isinstance(settings.EMBEDDING_MODEL, str)

    def test_vector_size_is_positive_int(self):
        assert settings.VECTOR_SIZE > 0
        assert isinstance(settings.VECTOR_SIZE, int)

    def test_lang_coverage_map_has_core_languages(self):
        for lang in ("en", "hi"):
            assert lang in settings.LANG_COVERAGE_MAP

    def test_thresholds_are_valid(self):
        assert 0.0 <= settings.FAKE_THRESHOLD <= 1.0
        assert 0.0 <= settings.REAL_THRESHOLD <= 1.0
        assert settings.FAKE_THRESHOLD > settings.REAL_THRESHOLD


class TestSources:
    def test_all_sources_non_empty(self):
        assert len(ALL_SOURCES) > 0

    def test_tier0_are_fact_checkers(self):
        for src in TIER0_SOURCES:
            assert src.is_fact_checker is True
            assert src.tier == 0

    def test_credibility_in_valid_range(self):
        for src in ALL_SOURCES:
            assert 0.0 <= src.credibility <= 1.0, f"{src.key} has invalid credibility"

    def test_tier_values_valid(self):
        for src in ALL_SOURCES:
            assert src.tier in (0, 1, 2, 3), f"{src.key} has invalid tier {src.tier}"

    def test_source_keys_unique(self):
        keys = [s.key for s in ALL_SOURCES]
        assert len(keys) == len(set(keys)), "Duplicate source keys found"

    def test_get_source_returns_correct_source(self):
        src = get_source("altnews_en")
        assert src.name == "AltNews"

    def test_get_source_raises_for_unknown(self):
        with pytest.raises(KeyError):
            get_source("nonexistent_source_xyz")

    def test_each_source_has_languages(self):
        for src in ALL_SOURCES:
            assert len(src.languages) > 0, f"{src.key} has no languages"

    def test_source_registry_matches_all_sources(self):
        assert len(SOURCE_REGISTRY) == len(ALL_SOURCES)

    def test_tier0_override_eligible(self):
        src = get_source("altnews_en")
        assert is_tier0_override_eligible(src) is True

    def test_government_source_not_tier0_eligible(self):
        """PIB Fact Check is government and should NOT be tier0 eligible."""
        for src in ALL_SOURCES:
            if src.is_government:
                assert is_tier0_override_eligible(src) is False
