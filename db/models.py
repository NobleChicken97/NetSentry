"""
SQLAlchemy 2.0 async ORM models for detection results and news items.

India note: rag_language_coverage and awaiting_tier1_confirmation are indexed
columns because (a) the source-gate recheck loop polls pending stories every
30 minutes, and (b) the public API filters stories by language and must attach
coverage warnings without re-deriving them.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    JSON,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class NewsItemRow(Base):
    __tablename__ = "news_items"

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    content: Mapped[str] = mapped_column(Text, default="")
    url: Mapped[str] = mapped_column(Text, nullable=False)
    source_key: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    source_name: Mapped[str] = mapped_column(String(128), nullable=False)
    source_credibility: Mapped[float] = mapped_column(Float, nullable=False)
    source_tier: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    language: Mapped[str] = mapped_column(String(8), default="en", index=True)
    rag_language_coverage: Mapped[str] = mapped_column(String(8), default="none")
    topic_tags: Mapped[list] = mapped_column(JSON, default=list)
    spread_count: Mapped[int] = mapped_column(Integer, default=0)
    fake_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    label: Mapped[str | None] = mapped_column(String(16), nullable=True)
    cluster_id: Mapped[str | None] = mapped_column(
        String(16), ForeignKey("detection_results.cluster_id"), nullable=True, index=True
    )


class DetectionResultRow(Base):
    __tablename__ = "detection_results"

    cluster_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    headline: Mapped[str] = mapped_column(Text, nullable=False)
    content_score: Mapped[float] = mapped_column(Float, nullable=False)
    temporal_score: Mapped[float] = mapped_column(Float, nullable=False)
    source_score: Mapped[float] = mapped_column(Float, nullable=False)
    cross_source_score: Mapped[float] = mapped_column(Float, nullable=False)
    final_score: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    label: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    explanation: Mapped[str] = mapped_column(Text, default="")
    debug_explanation: Mapped[str] = mapped_column(Text, default="")
    source_breakdown: Mapped[list] = mapped_column(JSON, default=list)
    rag_language_coverage: Mapped[str] = mapped_column(String(8), default="none")
    awaiting_tier1_confirmation: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    fact_checker_verdict: Mapped[str | None] = mapped_column(String(16), nullable=True)
    rag_verdict: Mapped[str | None] = mapped_column(String(16), nullable=True)
    rag_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    tgnn_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    virality_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    cib_detected: Mapped[bool] = mapped_column(Boolean, default=False)
    actor_cluster_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    topic_tags: Mapped[list] = mapped_column(JSON, default=list)
    language: Mapped[str] = mapped_column(String(8), default="en", index=True)
    scored_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    first_scored_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    items: Mapped[list[NewsItemRow]] = relationship(backref="cluster", lazy="selectin")


class ApiKeyRow(Base):
    """API keys for the public platform (Phase 4 auth middleware)."""
    __tablename__ = "api_keys"

    key_hash: Mapped[str] = mapped_column(String(64), primary_key=True)   # SHA-256 of key
    owner: Mapped[str] = mapped_column(String(128), nullable=False)
    tier: Mapped[str] = mapped_column(String(16), default="free")          # free | pro | partner
    rate_limit_per_minute: Mapped[int] = mapped_column(Integer, default=60)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    revoked: Mapped[bool] = mapped_column(Boolean, default=False, index=True)


# Composite index for the top-N query: label + final_score ordering
Index("ix_results_label_score", DetectionResultRow.label, DetectionResultRow.final_score.desc())


class FeedbackRow(Base):
    """Analyst feedback on a machine verdict.

    One row per review action. This is the data-collection surface for the
    calibration and human-in-the-loop work: the machine label, the analyst
    label, self-rated confidence, which evidence cards were opened, and the
    time taken are all recorded together.
    """
    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    claim_id: Mapped[str] = mapped_column(String(64), index=True)
    headline: Mapped[str | None] = mapped_column(Text, nullable=True)
    machine_label: Mapped[str] = mapped_column(String(16))
    analyst_label: Mapped[str] = mapped_column(String(16))
    confidence: Mapped[int | None] = mapped_column(Integer, nullable=True)   # 1-5 self-rated
    language: Mapped[str | None] = mapped_column(String(8), nullable=True, index=True)
    evidence_opened: Mapped[str | None] = mapped_column(Text, nullable=True)  # JSON list
    seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    analyst_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
