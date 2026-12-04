"""
Central configuration for the India Fake News Detection Platform.
All thresholds, model names, and service URLs are defined here.
Environment variables override defaults via os.getenv().

Never hardcode API keys, DB URLs, or score thresholds anywhere else in the codebase.
"""

from __future__ import annotations

import os
from typing import Final


# ---------------------------------------------------------------------------
# Database / service URLs
# ---------------------------------------------------------------------------

DATABASE_URL: Final[str] = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://postgres:postgres@localhost:5432/fakenews",
)
REDIS_URL: Final[str] = os.getenv("REDIS_URL", "redis://localhost:6379/0")
QDRANT_URL: Final[str] = os.getenv("QDRANT_URL", "http://localhost:6333")
NEO4J_URI: Final[str] = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER: Final[str] = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD: Final[str] = os.getenv("NEO4J_PASSWORD", "")

GROQ_API_KEY: Final[str | None] = os.getenv("GROQ_API_KEY")   # None = skip LLM step gracefully
GROQ_MODEL: Final[str] = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
RAG_ENABLED: Final[bool] = os.getenv("RAG_ENABLED", "true").strip().lower() not in {"0", "false", "no", "off"}
TWITTER_BEARER_TOKEN: Final[str | None] = os.getenv("TWITTER_BEARER_TOKEN")
TELEGRAM_API_ID: Final[int | None] = int(os.getenv("TELEGRAM_API_ID", "0")) or None
TELEGRAM_API_HASH: Final[str | None] = os.getenv("TELEGRAM_API_HASH")


# ---------------------------------------------------------------------------
# ML models
# ---------------------------------------------------------------------------

EMBEDDING_MODEL: Final[str] = "paraphrase-multilingual-MiniLM-L12-v2"
CLASSIFICATION_MODEL: Final[str] = "google/muril-base-cased"
VECTOR_SIZE: Final[int] = 384
QDRANT_COLLECTION: Final[str] = "indian_fakenews_kb"


# ---------------------------------------------------------------------------
# Detection score formula weights — DO NOT CHANGE without user approval
# ---------------------------------------------------------------------------

WEIGHT_CONTENT: Final[float] = 0.35
WEIGHT_TEMPORAL: Final[float] = 0.20
WEIGHT_SOURCE: Final[float] = 0.30
WEIGHT_CROSS_SOURCE: Final[float] = 0.15

assert abs(WEIGHT_CONTENT + WEIGHT_TEMPORAL + WEIGHT_SOURCE + WEIGHT_CROSS_SOURCE - 1.0) < 1e-9, \
    "Score weights must sum to 1.0"


# ---------------------------------------------------------------------------
# Decision thresholds
# ---------------------------------------------------------------------------

FAKE_THRESHOLD: Final[float] = float(os.getenv("FAKE_THRESHOLD", "0.60"))
REAL_THRESHOLD: Final[float] = float(os.getenv("REAL_THRESHOLD", "0.35"))

# Hard override floors/ceilings applied after Tier 0 fact-checker verdict
TIER0_FAKE_FLOOR: Final[float] = 0.85
TIER0_REAL_CEILING: Final[float] = 0.25

# RAG-verdict floor/ceiling: for single-item submissions (no clustered Tier 0
# item), temporal_score and cross_source_score are structurally 0, capping
# final_score at 0.35*0.9 + 0.30*0.7 = 0.525 — below FAKE_THRESHOLD for any
# input, no matter how confident RAG/Groq is. Mirrors TIER0_FAKE_FLOOR: a
# confident RAG/Groq verdict is itself evidence and should be able to clear
# the label threshold on its own.
RAG_FAKE_FLOOR: Final[float] = 0.65
RAG_REAL_CEILING: Final[float] = 0.30
RAG_FLOOR_MIN_CONFIDENCE: Final[float] = 0.70   # rag_confidence must clear this to apply

# RAG similarity bands
RAG_HIGH_SIM: Final[float] = 0.92   # use verdict directly, no LLM (near-exact match only)
RAG_LOW_SIM: Final[float] = 0.40    # below this → return None (heuristic takes over)

# Source-gate recheck cadence (seconds) and max wait before archiving as UNVERIFIED
SOURCE_GATE_RECHECK_SECONDS: Final[int] = 30 * 60    # 30 minutes
SOURCE_GATE_MAX_WAIT_SECONDS: Final[int] = 2 * 60 * 60  # 2 hours


# ---------------------------------------------------------------------------
# RAG coverage multipliers — the weak-language honesty rule
# ---------------------------------------------------------------------------

COVERAGE_MULTIPLIER: Final[dict[str, float]] = {
    "strong":  1.00,
    "partial": 0.90,
    "weak":    0.75,
    "none":    0.60,
}

# Languages → coverage tier (drives confidence penalty and public coverage_warning)
LANG_COVERAGE_MAP: Final[dict[str, str]] = {
    "en":      "strong",
    "hi":      "strong",
    "hi-Latn": "strong",   # Hinglish → Hindi pipeline
    "te":      "partial",  # Factly covers Telugu somewhat
    "bn":      "partial",  # BOOM covers Bengali partially
    "ta":      "partial",  # Fact Crescendo covers Tamil
    "mr":      "weak",
    "gu":      "partial",  # Fact Crescendo covers Gujarati
    "pa":      "weak",
}


# ---------------------------------------------------------------------------
# High-risk topic keywords — bilingual (extend per language as needed)
# ---------------------------------------------------------------------------

HIGH_RISK_TOPICS: Final[dict[str, list[str]]] = {
    "electoral": [
        "election", "voting", "EVM", "ballot", "voter roll",
        "चुनाव", "मतदान",
    ],
    "communal": [
        "cow", "beef", "temple", "mosque", "riot", "lynching",
        "गाय", "मंदिर", "मस्जिद",
    ],
    "security": [
        "Pakistan", "Kashmir", "border", "army", "surgical strike",
        "पाकिस्तान", "कश्मीर",
    ],
    "health": [
        "vaccine", "medicine", "cure", "epidemic", "virus",
        "वैक्सीन", "दवा",
    ],
    "financial": [
        "rupee", "RBI", "bank run", "demonetisation", "economy",
        "रुपया", "बैंक",
    ],
    "celebrity": [
        "death", "dead", "died", "passes away", "Bollywood",
        "मृत्यु", "निधन",
    ],
    "disaster": [
        "flood", "earthquake", "casualties", "missing",
        "बाढ़", "भूकंप",
    ],
}

# Flat set for O(1) membership checks in apply_source_gate
HIGH_RISK_TOPICS_FLAT: Final[set[str]] = set(HIGH_RISK_TOPICS.keys())


# ---------------------------------------------------------------------------
# API settings
# ---------------------------------------------------------------------------

API_V1_PREFIX: Final[str] = "/v1"
API_KEY_HEADER: Final[str] = "X-API-Key"
DEFAULT_RATE_LIMIT_PER_MINUTE: Final[int] = int(os.getenv("RATE_LIMIT_PER_MIN", "60"))
CORS_ORIGINS: Final[list[str]] = os.getenv(
    "CORS_ORIGINS", "http://localhost:3000,http://localhost:5173"
).split(",")


# ---------------------------------------------------------------------------
# Pipeline settings
# ---------------------------------------------------------------------------

POLL_INTERVAL_SECONDS: Final[int] = int(os.getenv("POLL_INTERVAL_SECONDS", "300"))  # 5 min
TOP_N_STORIES: Final[int] = int(os.getenv("TOP_N_STORIES", "20"))
MAX_CLUSTER_AGE_HOURS: Final[int] = int(os.getenv("MAX_CLUSTER_AGE_HOURS", "48"))


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

LOG_LEVEL: Final[str] = os.getenv("LOG_LEVEL", "INFO")
LOG_JSON: Final[bool] = os.getenv("LOG_JSON", "true").lower() == "true"
