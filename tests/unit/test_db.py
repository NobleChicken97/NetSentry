"""
Unit tests for db.models, db.postgres_store, and db.redis_cache.
"""

import pytest
from db import models
from db.postgres_store import PostgresStore, shared_store
from db.redis_cache import RedisCache


class TestDbModels:
    def test_models_module_importable(self):
        assert models is not None

    def test_has_model_definitions(self):
        public_attrs = [a for a in dir(models) if not a.startswith("_")]
        assert len(public_attrs) > 0


class TestPostgresStore:
    def test_shared_store_exists(self):
        assert shared_store is not None

    def test_store_is_instantiable(self):
        store = PostgresStore()
        assert store is not None
        assert hasattr(store, "connect")
        assert hasattr(store, "close")
        assert hasattr(store, "available")

    @pytest.mark.asyncio
    async def test_store_connect_does_not_crash(self):
        store = PostgresStore()
        await store.connect()
        # Should degrade gracefully if no DB is running
        assert store.available in (True, False)
        await store.close()


class TestRedisCache:
    def test_cache_instantiable(self):
        cache = RedisCache()
        assert cache is not None
        assert hasattr(cache, "connect")
        assert hasattr(cache, "close")
        assert hasattr(cache, "available")

    @pytest.mark.asyncio
    async def test_cache_connect_does_not_crash(self):
        cache = RedisCache()
        await cache.connect()
        assert cache.available in (True, False)
        await cache.close()
