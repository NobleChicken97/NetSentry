"""
Qdrant knowledge-base read interface for RAG scoring.
Searches the indian_fakenews_kb collection (filled by rag/ingester.py since
day one) and returns scored fact-checker matches.

India note: the knowledge base is rich in English/Hindi and sparse in
Tamil/Marathi/Gujarati/Punjabi — a low match count in those languages is
expected and feeds the weak-coverage honesty rule, not an error condition.
Graceful degradation: Qdrant unreachable → empty results + warning, never a crash.
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from typing import Any, Optional

from config.settings import QDRANT_COLLECTION, QDRANT_URL

logger = logging.getLogger(__name__)


@dataclass
class KBMatch:
    """One fact-checker document matched from Qdrant."""
    title: str
    content: str
    source: str
    verdict: str            # fake | real | misleading | unverified
    url: str
    language: str
    rag_language_coverage: str
    similarity: float       # cosine similarity to the query


class KnowledgeBase:
    """Async read client for the fact-checker knowledge base."""

    def __init__(self, url: str = QDRANT_URL) -> None:
        self._url = url
        self._client: Any = None

    async def _get_client(self):
        if self._client is None:
            try:
                from qdrant_client import AsyncQdrantClient
                self._client = AsyncQdrantClient(url=self._url)
            except ImportError:
                logger.warning("qdrant-client not installed; knowledge base disabled")
            except Exception as exc:
                logger.warning("Could not create Qdrant client: %s", exc)
        return self._client

    async def search(self, vector: list[float], top_k: int = 5) -> list[KBMatch]:
        """
        Search the knowledge base for the top_k nearest fact-checker documents.
        Returns [] on any failure — callers treat empty as 'no RAG signal'.
        """
        client = await self._get_client()
        if client is None:
            return []

        try:
            response = await client.query_points(
                collection_name=QDRANT_COLLECTION,
                query=vector,
                limit=top_k,
                with_payload=True,
            )
            hits = response.points
        except Exception as exc:
            logger.warning("Qdrant search failed (%s); RAG signal unavailable", exc)
            return []

        matches: list[KBMatch] = []
        for hit in hits:
            payload = hit.payload or {}
            matches.append(KBMatch(
                title=payload.get("title", ""),
                content=payload.get("content", ""),
                source=payload.get("source_name", payload.get("source", "")),
                verdict=payload.get("verdict", "unverified"),
                url=payload.get("url", ""),
                language=payload.get("language", "en"),
                rag_language_coverage=payload.get("rag_language_coverage", "none"),
                similarity=float(hit.score),
            ))
        return matches

    async def count(self) -> Optional[int]:
        """Total points in the fact-checker collection, or None if unreachable."""
        client = await self._get_client()
        if client is None:
            return None
        try:
            info = await client.get_collection(QDRANT_COLLECTION)
            return info.points_count
        except Exception as exc:
            logger.warning("Qdrant count failed (%s); KB size unavailable", exc)
            return None

    async def close(self) -> None:
        if self._client is not None:
            with contextlib.suppress(Exception):
                await self._client.close()
            self._client = None
