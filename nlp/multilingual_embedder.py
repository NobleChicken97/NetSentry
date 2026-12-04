"""
Async-compatible multilingual text embedder using paraphrase-multilingual-MiniLM-L12-v2.
Covers all 17 Indian languages + English at 384-dimensional dense vectors.
Model is loaded once and cached as a module-level singleton.

India note: This model is the ONLY embedder in the system. It handles Devanagari,
Tamil script, Telugu script, Bengali script, Gujarati, Gurmukhi, and Hinglish
without per-language special-casing. Deduplication must use these embeddings —
TF-IDF whitespace tokenisation silently fails on all Indian scripts.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

import numpy as np

from config.settings import EMBEDDING_MODEL

logger = logging.getLogger(__name__)

_model_instance = None
_model_lock = asyncio.Lock()


def _load_model():
    """Load SentenceTransformer model synchronously (call once at startup)."""
    global _model_instance
    if _model_instance is not None:
        return _model_instance
    try:
        from sentence_transformers import SentenceTransformer
        _model_instance = SentenceTransformer(EMBEDDING_MODEL)
        logger.info("Loaded embedding model: %s", EMBEDDING_MODEL)
    except Exception as exc:
        logger.error("Could not load embedding model %s: %s", EMBEDDING_MODEL, exc)
        _model_instance = None
    return _model_instance


async def get_model():
    """Get or lazily load the embedding model (thread-safe via asyncio lock)."""
    global _model_instance
    if _model_instance is not None:
        return _model_instance
    async with _model_lock:
        if _model_instance is None:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, _load_model)
    return _model_instance


async def embed_texts(texts: list[str]) -> Optional[list[list[float]]]:
    """
    Embed a list of texts. Returns list of 384-dim float vectors, or None on failure.
    Never raises — callers must handle None as "embedding unavailable".
    """
    if not texts:
        return []
    model = await get_model()
    if model is None:
        logger.warning("Embedding model unavailable; returning None")
        return None
    try:
        loop = asyncio.get_event_loop()
        vectors = await loop.run_in_executor(
            None,
            lambda: model.encode(texts, show_progress_bar=False),
        )
        return [v.tolist() for v in vectors]
    except Exception as exc:
        logger.error("embed_texts failed: %s", exc)
        return None


async def embed_single(text: str) -> Optional[list[float]]:
    """Embed a single text string. Returns 384-dim vector or None."""
    results = await embed_texts([text])
    if results is None or not results:
        return None
    return results[0]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors. Returns 0.0 if either is zero-norm."""
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    norm_a = np.linalg.norm(va)
    norm_b = np.linalg.norm(vb)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))
