"""Guards against heavy ML/vector-store deps leaking back into module scope.

The RAG ingester/backfill modules also host pure verdict/topic helpers. When those
modules imported `sentence_transformers` or `qdrant_client` at module scope, the
helpers became unimportable without a multi-gigabyte torch install, which broke
test collection and violated the project's fallback-first rule (PLAN.md §3.4).

These tests are AST-based on purpose: they hold even on a machine where the heavy
packages *are* installed, so the guard cannot be satisfied by accident.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

HEAVY_MODULES = {"sentence_transformers", "qdrant_client", "torch", "transformers"}
GUARDED_FILES = [
    Path(__file__).resolve().parents[2] / "rag" / "ingester.py",
    Path(__file__).resolve().parents[2] / "rag" / "backfill.py",
]


def _module_scope_imports(path: Path) -> set[str]:
    """Return top-level (module-scope) imported module names for a file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


@pytest.mark.parametrize("path", GUARDED_FILES, ids=lambda p: p.name)
def test_heavy_deps_are_not_imported_at_module_scope(path: Path) -> None:
    leaked = _module_scope_imports(path) & HEAVY_MODULES

    assert not leaked, (
        f"{path.name} imports {sorted(leaked)} at module scope. Keep these behind a "
        "function-local import so pure helpers import without a torch install."
    )


def test_pure_rag_helpers_import_without_heavy_deps() -> None:
    """The verdict/topic helpers must be usable with no ML stack present."""
    from rag.backfill import verdict_from_wp_categories
    from rag.ingester import extract_topic_tags

    assert verdict_from_wp_categories(["Fact Check"], "This is false", "body") == "fake"
    assert isinstance(extract_topic_tags("Caste politics in Maharashtra"), list)
