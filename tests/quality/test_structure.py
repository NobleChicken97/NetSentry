"""
Code quality and structure tests.
Validates module imports, package structure, and repository integrity.
"""

import importlib
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class TestImports:
    """Verify all core Python packages import cleanly."""

    @pytest.mark.parametrize("module_name", [
        "api",
        "api.main",
        "api.serializers",
        "api.routes.check",
        "api.routes.stats",
        "api.routes.stories",
        "actors",
        "actors.cluster",
        "actors.traces",
        "actors.detector",
        "actors.adapters",
        "config",
        "config.settings",
        "config.sources",
        "core",
        "core.deduplicator",
        "db",
        "db.models",
        "db.postgres_store",
        "db.redis_cache",
        "graph",
        "graph.builder",
        "graph.adapters",
        "models",
        "models.detector",
        "nlp",
        "nlp.language_detector",
        "nlp.multilingual_embedder",
        "rag",
        "rag.knowledge_base",
        "rag.rag_scorer",
        "rag.embedder",
        "sources",
        "sources.fetcher",
        "pipeline",
    ])
    def test_no_import_error(self, module_name):
        mod = importlib.import_module(module_name)
        assert mod is not None


class TestPackageStructure:
    """Verify every Python package directory has __init__.py."""

    PACKAGES = [
        "api", "api/routes", "api/middleware",
        "actors", "config", "core", "db",
        "graph", "models", "nlp", "rag", "sources",
    ]

    @pytest.mark.parametrize("pkg_path", PACKAGES)
    def test_init_py_exists(self, pkg_path):
        init_file = PROJECT_ROOT / pkg_path / "__init__.py"
        assert init_file.exists(), f"Missing __init__.py in {pkg_path}/"


class TestRequiredFiles:
    """Critical project files must exist."""

    @pytest.mark.parametrize("filepath", [
        "run.py",
        "pipeline.py",
        "requirements.txt",
        "pyproject.toml",
        "pytest.ini",
        ".env.example",
        ".gitignore",
        "README.md",
    ])
    def test_required_file_exists(self, filepath):
        assert (PROJECT_ROOT / filepath).exists(), f"Missing required file: {filepath}"


class TestWebFrontend:
    """Verify the web frontend files are in place."""

    @pytest.mark.parametrize("filepath", [
        "web/index.html",
        "web/evaluator.html",
        "web/monitoring.html",
        "web/soon.html",
        "web/assets/js/main.js",
        "web/assets/js/tailwind-config.js",
        "web/assets/css/style.css",
    ])
    def test_frontend_file_exists(self, filepath):
        assert (PROJECT_ROOT / filepath).exists(), f"Missing frontend file: {filepath}"
