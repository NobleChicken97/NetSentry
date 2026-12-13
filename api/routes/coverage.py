"""Language-coverage monitor: configured coverage tier + retrieval probe recall.

The product already warns when a language has weak fact-check coverage. This
endpoint makes the underlying picture visible: the coverage tier, the retrieval
probe's per-language recall@1 for MiniLM and e5-small, and the total KB size.
It is read-only and does not change the verdict path.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import APIRouter, Depends

from api.middleware.ratelimit import rate_limited_key
from config.settings import LANG_COVERAGE_MAP
from rag.knowledge_base import KnowledgeBase

router = APIRouter(prefix="/v1/coverage", tags=["coverage"])

REPORT_PATH = Path(
    os.getenv("RETRIEVAL_REPORT_PATH", "data/processed/retrieval_report.json")
)
_kb = KnowledgeBase()


def _model_label(name: str) -> str:
    lowered = name.lower()
    if "e5" in lowered:
        return "e5-small"
    if "minilm" in lowered:
        return "MiniLM"
    return name


def _probe_report() -> dict:
    if not REPORT_PATH.exists():
        return {}
    try:
        return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _probe_by_language(report: dict) -> dict[str, dict]:
    result: dict[str, dict] = {}
    for model_name, model in (report.get("models") or {}).items():
        label = _model_label(model_name)
        for language, metrics in (model.get("by_language") or {}).items():
            result.setdefault(language, {})[label] = metrics.get("recall@1")
    return result


@router.get("")
async def coverage(key=Depends(rate_limited_key)):
    """Per-language coverage tier, probe recall, and total KB size."""
    report = _probe_report()
    by_language = _probe_by_language(report)
    try:
        kb_count = await _kb.count()
    except Exception:
        kb_count = None

    languages = []
    for code, tier in LANG_COVERAGE_MAP.items():
        probe = by_language.get(code)
        if probe is None and code == "hi-Latn":
            probe = by_language.get("hi")
        languages.append({"code": code, "coverage": tier, "probe": probe or {}})

    return {
        "languages": languages,
        "kb_count": kb_count,
        "probe_available": bool(by_language),
        "api_version": "v1",
    }
