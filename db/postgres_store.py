"""
Async PostgreSQL persistence for detection results and news items.
Falls back to an in-memory store when Postgres is unreachable so the
pipeline never crashes (graceful-degradation mandate).

India note: get_pending_recheck() drives the source-gate loop — every
awaiting_tier1_confirmation story (high-risk topic, no Tier 1 source yet)
is re-evaluated every 30 minutes until confirmed or 2 hours elapse.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select, update, func
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from config.settings import DATABASE_URL
from db.models import Base, DetectionResultRow, FeedbackRow, NewsItemRow
from models.detector import DetectionResult
from sources.fetcher import NewsItem

logger = logging.getLogger(__name__)


class PostgresStore:
    """
    Primary persistence layer. All methods are safe: on DB failure they log
    a warning and fall back to the in-memory mirror, never raising upward.
    """

    def __init__(self, database_url: str = DATABASE_URL) -> None:
        self._url = database_url
        self._engine = None
        self._session_factory: Optional[async_sessionmaker] = None
        self._available = False
        # In-memory mirror — fallback when Postgres is down
        self._mem_results: dict[str, DetectionResult] = {}
        self._mem_pending: dict[str, datetime] = {}
        self._mem_feedback: list[dict] = []

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def connect(self) -> bool:
        """Initialise engine and create tables. Returns True if Postgres is usable."""
        try:
            self._engine = create_async_engine(self._url, pool_size=5, max_overflow=10)
            async with self._engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            self._session_factory = async_sessionmaker(self._engine, expire_on_commit=False)
            self._available = True
            logger.info("PostgresStore connected")
        except Exception as exc:
            logger.warning("Postgres unavailable (%s); using in-memory store", exc)
            self._available = False
        return self._available

    async def close(self) -> None:
        if self._engine is not None:
            await self._engine.dispose()

    @property
    def available(self) -> bool:
        return self._available

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    async def save_result(self, result: DetectionResult, items: list[NewsItem] | None = None) -> None:
        """Upsert a detection result and its associated items. Never raises."""
        self._mem_results[result.cluster_id] = result
        if result.awaiting_tier1_confirmation:
            self._mem_pending.setdefault(result.cluster_id, datetime.now(timezone.utc))
        else:
            self._mem_pending.pop(result.cluster_id, None)

        if not self._available:
            return

        try:
            async with self._session_factory() as session:
                row = await session.get(DetectionResultRow, result.cluster_id)
                if row is None:
                    row = DetectionResultRow(
                        cluster_id=result.cluster_id,
                        first_scored_at=result.scored_at,
                    )
                    session.add(row)

                row.headline = result.headline
                row.content_score = result.content_score
                row.temporal_score = result.temporal_score
                row.source_score = result.source_score
                row.cross_source_score = result.cross_source_score
                row.final_score = result.final_score
                row.label = result.label
                row.confidence = result.confidence
                row.explanation = result.explanation
                row.debug_explanation = result.debug_explanation
                row.source_breakdown = result.source_breakdown
                row.rag_language_coverage = result.rag_language_coverage
                row.awaiting_tier1_confirmation = result.awaiting_tier1_confirmation
                row.fact_checker_verdict = result.fact_checker_verdict
                row.rag_verdict = result.rag_verdict
                row.rag_confidence = result.rag_confidence
                row.tgnn_score = result.tgnn_score
                row.virality_score = result.virality_score
                row.cib_detected = result.cib_detected
                row.actor_cluster_id = result.actor_cluster_id
                row.topic_tags = result.topic_tags
                row.scored_at = result.scored_at

                if items:
                    row.language = items[0].language
                    for item in items:
                        existing = await session.get(NewsItemRow, item.id)
                        if existing is None:
                            session.add(NewsItemRow(
                                id=item.id,
                                title=item.title,
                                content=item.content,
                                url=item.url,
                                source_key=item.source_key,
                                source_name=item.source_name,
                                source_credibility=item.source_credibility,
                                source_tier=item.source_tier,
                                published_at=item.published_at,
                                fetched_at=item.fetched_at,
                                language=item.language,
                                rag_language_coverage=item.rag_language_coverage,
                                topic_tags=item.topic_tags,
                                spread_count=item.spread_count,
                                fake_probability=item.fake_probability,
                                label=item.label,
                                cluster_id=result.cluster_id,
                            ))

                await session.commit()
        except Exception as exc:
            logger.warning("save_result DB write failed (%s); in-memory only", exc)

    async def clear_pending(self, cluster_id: str) -> None:
        """Mark a story as no longer awaiting Tier 1 confirmation."""
        self._mem_pending.pop(cluster_id, None)
        if cluster_id in self._mem_results:
            self._mem_results[cluster_id].awaiting_tier1_confirmation = False
        if not self._available:
            return
        try:
            async with self._session_factory() as session:
                await session.execute(
                    update(DetectionResultRow)
                    .where(DetectionResultRow.cluster_id == cluster_id)
                    .values(awaiting_tier1_confirmation=False)
                )
                await session.commit()
        except Exception as exc:
            logger.warning("clear_pending DB write failed (%s)", exc)

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    async def get_result(self, cluster_id: str) -> Optional[DetectionResult]:
        """Fetch a single result; in-memory mirror is authoritative for recency."""
        if cluster_id in self._mem_results:
            return self._mem_results[cluster_id]
        if not self._available:
            return None
        try:
            async with self._session_factory() as session:
                row = await session.get(DetectionResultRow, cluster_id)
                return self._row_to_result(row) if row else None
        except Exception as exc:
            logger.warning("get_result DB read failed (%s)", exc)
            return None

    async def get_top_n(
        self, n: int = 20, language: Optional[str] = None
    ) -> list[DetectionResult]:
        """Top-n stories by final_score descending, optionally filtered by language."""
        if not self._available:
            results = sorted(
                self._mem_results.values(), key=lambda r: r.final_score, reverse=True
            )
            return results[:n]
        try:
            async with self._session_factory() as session:
                stmt = (
                    select(DetectionResultRow)
                    .order_by(DetectionResultRow.final_score.desc())
                    .limit(n)
                )
                if language:
                    stmt = stmt.where(DetectionResultRow.language == language)
                rows = (await session.execute(stmt)).scalars().all()
                return [self._row_to_result(r) for r in rows]
        except Exception as exc:
            logger.warning("get_top_n DB read failed (%s); using memory", exc)
            results = sorted(
                self._mem_results.values(), key=lambda r: r.final_score, reverse=True
            )
            return results[:n]

    async def get_pending_recheck(self) -> list[tuple[DetectionResult, datetime]]:
        """All stories awaiting Tier 1 confirmation, with their first-scored time."""
        if not self._available:
            return [
                (self._mem_results[cid], ts)
                for cid, ts in self._mem_pending.items()
                if cid in self._mem_results
            ]
        try:
            async with self._session_factory() as session:
                stmt = select(DetectionResultRow).where(
                    DetectionResultRow.awaiting_tier1_confirmation.is_(True)
                )
                rows = (await session.execute(stmt)).scalars().all()
                return [(self._row_to_result(r), r.first_scored_at) for r in rows]
        except Exception as exc:
            logger.warning("get_pending_recheck DB read failed (%s)", exc)
            return [
                (self._mem_results[cid], ts)
                for cid, ts in self._mem_pending.items()
                if cid in self._mem_results
            ]

    # ------------------------------------------------------------------
    # Analyst feedback
    # ------------------------------------------------------------------

    async def save_feedback(self, payload: dict) -> int:
        """Persist one analyst feedback row. Returns the row id (0 in degraded mode)."""
        self._mem_feedback.append(dict(payload))
        if not self._available:
            return 0
        try:
            async with self._session_factory() as session:
                row = FeedbackRow(**payload)
                session.add(row)
                await session.commit()
                await session.refresh(row)
                return int(row.id)
        except Exception as exc:
            logger.warning("save_feedback DB write failed (%s); in-memory only", exc)
            return 0

    async def feedback_stats(self) -> dict:
        """Counts for the analyst review dashboard. Never raises."""
        if not self._available:
            from collections import Counter
            rows = self._mem_feedback
            return {
                "total": len(rows),
                "by_analyst_label": dict(Counter(r.get("analyst_label") for r in rows)),
                "by_machine_label": dict(Counter(r.get("machine_label") for r in rows)),
                "by_language": dict(Counter(r.get("language") for r in rows)),
            }
        try:
            async with self._session_factory() as session:
                total = await session.scalar(select(func.count()).select_from(FeedbackRow))
                by_analyst = dict((await session.execute(
                    select(FeedbackRow.analyst_label, func.count()).group_by(FeedbackRow.analyst_label)
                )).all())
                by_machine = dict((await session.execute(
                    select(FeedbackRow.machine_label, func.count()).group_by(FeedbackRow.machine_label)
                )).all())
                by_language = dict((await session.execute(
                    select(FeedbackRow.language, func.count()).group_by(FeedbackRow.language)
                )).all())
            return {
                "total": int(total or 0),
                "by_analyst_label": by_analyst,
                "by_machine_label": by_machine,
                "by_language": by_language,
            }
        except Exception as exc:
            logger.warning("feedback_stats DB read failed (%s)", exc)
            return {"total": 0, "by_analyst_label": {}, "by_machine_label": {}, "by_language": {}}

    async def get_feedback(self, limit: int = 1000) -> list[dict]:
        """Return the most recent feedback rows, newest first. Never raises."""
        if not self._available:
            return [dict(row) for row in self._mem_feedback[-limit:]]
        try:
            async with self._session_factory() as session:
                statement = (
                    select(FeedbackRow)
                    .order_by(FeedbackRow.created_at.desc())
                    .limit(limit)
                )
                rows = (await session.execute(statement)).scalars().all()
            return [
                {
                    "id": row.id,
                    "claim_id": row.claim_id,
                    "headline": row.headline,
                    "machine_label": row.machine_label,
                    "analyst_label": row.analyst_label,
                    "confidence": row.confidence,
                    "language": row.language,
                    "evidence_opened": row.evidence_opened,
                    "seconds": row.seconds,
                    "comment": row.comment,
                    "analyst_id": row.analyst_id,
                    "created_at": row.created_at.isoformat() if row.created_at else None,
                }
                for row in rows
            ]
        except Exception as exc:
            logger.warning("get_feedback DB read failed (%s)", exc)
            return []

    # ------------------------------------------------------------------
    # Mapping
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_result(row: DetectionResultRow) -> DetectionResult:
        return DetectionResult(
            cluster_id=row.cluster_id,
            headline=row.headline,
            content_score=row.content_score,
            temporal_score=row.temporal_score,
            source_score=row.source_score,
            cross_source_score=row.cross_source_score,
            final_score=row.final_score,
            label=row.label,
            confidence=row.confidence,
            explanation=row.explanation,
            debug_explanation=getattr(row, "debug_explanation", ""),
            source_breakdown=row.source_breakdown or [],
            language=row.language,
            rag_language_coverage=row.rag_language_coverage,
            awaiting_tier1_confirmation=row.awaiting_tier1_confirmation,
            fact_checker_verdict=row.fact_checker_verdict,
            rag_verdict=row.rag_verdict,
            rag_confidence=row.rag_confidence,
            tgnn_score=row.tgnn_score,
            virality_score=row.virality_score,
            cib_detected=row.cib_detected,
            actor_cluster_id=row.actor_cluster_id,
            topic_tags=row.topic_tags or [],
            scored_at=row.scored_at,
        )


# ---------------------------------------------------------------------------
# Process-wide singleton. pipeline.py and api/main.py MUST share this instance:
# in degraded (no-Postgres) mode each PostgresStore has its own in-memory
# mirror, so separate instances would make /v1/check results invisible to
# /v1/stories/top within the same process.
# ---------------------------------------------------------------------------

shared_store = PostgresStore()
