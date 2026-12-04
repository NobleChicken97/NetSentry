"""
RAG-specific embedding helper.
Embeds claims/stories in exactly the same format the ingester uses
(title + " " + content[:200]) so query vectors match stored vectors.

India note: delegates to the single multilingual MiniLM embedder in nlp/ —
one model for all Indian scripts and Hinglish; no per-language embedders.
"""

from __future__ import annotations

import logging
from typing import Optional

from nlp.multilingual_embedder import embed_single

logger = logging.getLogger(__name__)


def build_rag_text(title: str, content: str = "") -> str:
    """Canonical text format shared by ingester (write path) and scorer (read path)."""
    return f"{title} {content[:200]}".strip()


async def embed_claim(title: str, content: str = "") -> Optional[list[float]]:
    """
    Embed a claim for Qdrant search. Returns 384-dim vector or None on failure.
    Never raises — None means 'embedding unavailable, heuristic takes over'.
    """
    text = build_rag_text(title, content)
    if not text:
        return None
    try:
        return await embed_single(text)
    except Exception as exc:
        logger.error("embed_claim failed: %s", exc)
        return None
