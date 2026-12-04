"""
RAG verdict scorer: turns knowledge-base matches into a content score.

Query flow (per system spec):
  1. Detect language → set rag_language_coverage
  2. Embed title + " " + content[:200]
  3. Qdrant search top_k=5 → max_similarity
     > 0.92            → use top verdict directly, no LLM, conf = sim × coverage_mult
     0.40 – 0.92       → Groq with top-3 context; Groq down/unset → similarity score
     < 0.40            → return None (heuristic takes over)

India note: the coverage multiplier (strong 1.00 | partial 0.90 | weak 0.75 |
none 0.60) is the enforcement point of the weak-language honesty rule for RAG.
A high-similarity match in Tamil still gets penalized because Tamil fact-checker
coverage is weak. Qdrant or Groq failure anywhere → log warning, return None,
never crash.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Optional

import aiohttp

from config.settings import (
    COVERAGE_MULTIPLIER,
    GROQ_API_KEY,
    GROQ_MODEL,
    RAG_ENABLED,
    RAG_HIGH_SIM,
    RAG_LOW_SIM,
)
from nlp.language_detector import annotate_language
from rag.embedder import embed_claim
from rag.knowledge_base import KBMatch, KnowledgeBase

logger = logging.getLogger(__name__)

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"


@dataclass
class RAGVerdict:
    """Outcome of a RAG lookup for one claim."""
    verdict: str                 # FAKE | REAL | UNVERIFIED
    confidence: float            # already coverage-penalized
    fake_score: float            # contribution to content_score, in [0,1]
    max_similarity: float
    rag_language_coverage: str
    matched_source: Optional[str] = None
    matched_url: Optional[str] = None
    matched_title: Optional[str] = None
    used_llm: bool = False


def _verdict_to_fake_score(verdict: str) -> float:
    """Map a fact-checker verdict string to a fake-score contribution."""
    v = verdict.lower()
    if v in ("fake", "false", "misleading", "fabricated"):
        return 0.9
    if v in ("real", "true", "verified", "correct"):
        return 0.1
    return 0.5   # unverified / unclear


class RAGScorer:
    def __init__(self, kb: Optional[KnowledgeBase] = None) -> None:
        self._kb = kb or KnowledgeBase()

    async def score(self, title: str, content: str = "") -> Optional[RAGVerdict]:
        """
        Score a claim against the fact-checker knowledge base.
        Returns None when RAG has no usable signal (heuristic takes over).
        Never raises.
        """
        if not RAG_ENABLED:
            return None

        # 1. Language + coverage
        language, coverage = annotate_language(f"{title} {content[:200]}")
        coverage_mult = COVERAGE_MULTIPLIER.get(coverage, 0.60)

        # 2. Embed
        vector = await embed_claim(title, content)
        if vector is None:
            logger.warning("RAG embedding unavailable; returning None")
            return None

        # 3. Search
        matches = await self._kb.search(vector, top_k=5)
        if not matches:
            return None

        top = max(matches, key=lambda m: m.similarity)
        max_sim = top.similarity

        # Band 3: too dissimilar → no signal
        if max_sim < RAG_LOW_SIM:
            return None

        # Band 1: high similarity → direct verdict, no LLM
        if max_sim > RAG_HIGH_SIM:
            fake_score = _verdict_to_fake_score(top.verdict)
            verdict = "FAKE" if fake_score > 0.6 else ("REAL" if fake_score < 0.4 else "UNVERIFIED")
            return RAGVerdict(
                verdict=verdict,
                confidence=max_sim * coverage_mult,
                fake_score=fake_score,
                max_similarity=max_sim,
                rag_language_coverage=coverage,
                matched_source=top.source,
                matched_url=top.url,
                matched_title=top.title,
                used_llm=False,
            )

        # Band 2: ambiguous similarity → try Groq with top-3 context
        top3 = sorted(matches, key=lambda m: m.similarity, reverse=True)[:3]
        llm_result = await self._ask_groq(title, content, top3)
        if llm_result is not None:
            verdict, llm_conf = llm_result
            fake_score = _verdict_to_fake_score(verdict)
            return RAGVerdict(
                verdict=verdict.upper(),
                confidence=llm_conf * coverage_mult,
                fake_score=fake_score,
                max_similarity=max_sim,
                rag_language_coverage=coverage,
                matched_source=top.source,
                matched_url=top.url,
                matched_title=top.title,
                used_llm=True,
            )

        # Groq unavailable → fall back to similarity-weighted verdict
        fake_score = _verdict_to_fake_score(top.verdict)
        # Blend toward uncertainty proportional to similarity
        blended = 0.5 + (fake_score - 0.5) * max_sim
        verdict = "FAKE" if blended > 0.6 else ("REAL" if blended < 0.4 else "UNVERIFIED")
        return RAGVerdict(
            verdict=verdict,
            confidence=max_sim * coverage_mult,
            fake_score=blended,
            max_similarity=max_sim,
            rag_language_coverage=coverage,
            matched_source=top.source,
            matched_url=top.url,
            matched_title=top.title,
            used_llm=False,
        )

    # ------------------------------------------------------------------
    # Groq LLM reasoning (optional — graceful skip when unset/unavailable)
    # ------------------------------------------------------------------

    async def _ask_groq(
        self, title: str, content: str, context: list[KBMatch]
    ) -> Optional[tuple[str, float]]:
        """
        Ask Groq to compare the claim against fact-checker context.
        Returns (verdict, confidence) or None if Groq is unset/unavailable.
        """
        if not GROQ_API_KEY:
            logger.debug("GROQ_API_KEY unset; skipping LLM step")
            return None

        context_block = "\n\n".join(
            f"[{m.source}] ({m.verdict}, sim={m.similarity:.2f}): {m.title}\n{m.content[:300]}"
            for m in context
        )
        prompt = (
            "You are a fact-check assistant for Indian news. Compare the CLAIM "
            "against the FACT-CHECKER CONTEXT below and answer with strict JSON: "
            '{"verdict": "FAKE"|"REAL"|"UNVERIFIED", "confidence": 0.0-1.0}\n\n'
            f"CLAIM: {title}\n{content[:500]}\n\n"
            f"FACT-CHECKER CONTEXT:\n{context_block}"
        )

        payload = {
            "model": GROQ_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 100,
        }
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
        }

        try:
            async with aiohttp.ClientSession() as session, session.post(
                GROQ_API_URL, json=payload, headers=headers,
                timeout=aiohttp.ClientTimeout(total=20),
            ) as resp:
                if resp.status != 200:
                    logger.warning("Groq HTTP %d; falling back to similarity", resp.status)
                    return None
                data = await resp.json()
        except aiohttp.ClientError as exc:
            logger.warning("Groq network error (%s); falling back to similarity", exc)
            return None
        except Exception as exc:
            logger.warning("Groq unexpected error (%s); falling back to similarity", exc)
            return None

        try:
            text = data["choices"][0]["message"]["content"]
            # Extract the JSON object (model may wrap it in prose/fences)
            start, end = text.find("{"), text.rfind("}") + 1
            parsed = json.loads(text[start:end])
            verdict = str(parsed["verdict"]).upper()
            confidence = float(parsed["confidence"])
            if verdict not in ("FAKE", "REAL", "UNVERIFIED"):
                return None
            return verdict, max(0.0, min(confidence, 1.0))
        except Exception as exc:
            logger.warning("Could not parse Groq response (%s); falling back", exc)
            return None
