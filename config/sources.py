"""
Source registry: all news sources, fact-checkers, and social feeds with their
credibility scores, tiers, languages, and RSS/API endpoints.

Tier 0: Fact-checkers (hard-override verdicts — AltNews, BOOM, Factly, Vishvas).
Tier 1: High-credibility news (The Hindu, PTI, Indian Express, NDTV, ANI).
Tier 1.5: PIB Fact Check — government-run; treat as signal only, NOT Tier 0.
Tier 2: Moderate credibility (mainstream + regional language papers).
Tier 3: Low credibility / social (WhatsApp forwards, unverified social accounts).

India note: regional Tier 2 sources (Anandabazar, Thinanthi, Eenadu, Loksatta,
Divya Bhaskar, Tribune) are included specifically to detect story PRESENCE and
cross-source disagreement in weak-coverage languages (bn/ta/te/mr/gu/pa). They
are not fact-checkers — weight them as Tier 2 accordingly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class SourceConfig:
    key: str
    name: str
    credibility: float          # 0.0–1.0
    tier: int                   # 0=fact-checker … 3=social
    languages: list[str]        # ISO 639-1 codes this source primarily covers
    rss_url: Optional[str] = None
    api_url: Optional[str] = None
    is_fact_checker: bool = False
    is_government: bool = False  # True → never treat as Tier 0 hard override


# ---------------------------------------------------------------------------
# Tier 0 — Fact-checkers
# ---------------------------------------------------------------------------

TIER0_SOURCES: list[SourceConfig] = [
    SourceConfig(
        key="altnews_en",
        name="AltNews",
        credibility=0.97,
        tier=0,
        languages=["en", "hi"],
        rss_url="https://www.altnews.in/feed/",
        is_fact_checker=True,
    ),
    SourceConfig(
        key="altnews_hi",
        name="AltNews Hindi",
        credibility=0.97,
        tier=0,
        languages=["hi"],
        rss_url="https://www.altnews.in/hindi/feed/",  # was hindi.altnews.in (dead, HTTP 521) — fixed 2026-08-17
        is_fact_checker=True,
    ),
    SourceConfig(
        key="boom_en",
        name="BOOM Live",
        credibility=0.96,
        tier=0,
        languages=["en", "bn"],
        rss_url="https://www.boomlive.in/fact-check/feed",  # was /feed (only 3 items) — fixed 2026-08-17
        is_fact_checker=True,
    ),
    SourceConfig(
        key="boom_bn",
        name="BOOM Bengali",
        credibility=0.96,
        tier=0,
        languages=["bn"],
        rss_url="https://bangla.boomlive.in/feed",
        is_fact_checker=True,
    ),
    SourceConfig(
        key="factly_en",
        name="Factly",
        credibility=0.95,
        tier=0,
        languages=["en", "te"],
        rss_url="https://factly.in/category/fake-news/feed/",
        is_fact_checker=True,
    ),
    SourceConfig(
        key="factly_te",
        name="Factly Telugu",
        credibility=0.95,
        tier=0,
        languages=["te"],
        rss_url="https://factly.in/category/telugu/feed/",  # was telugu.factly.in (dead) — fixed 2026-08-17
        is_fact_checker=True,
    ),
    SourceConfig(
        key="vishvas_hi",
        name="Vishvas News",
        credibility=0.93,
        tier=0,
        languages=["hi", "en"],
        rss_url="https://www.vishvasnews.com/feed/",
        is_fact_checker=True,
    ),
    SourceConfig(
        key="vishvas_en",
        name="Vishvas News EN",
        credibility=0.93,
        tier=0,
        languages=["en"],
        rss_url="https://www.vishvasnews.com/english/feed/",
        is_fact_checker=True,
    ),
    SourceConfig(
        key="newschecker_en",
        name="Newschecker",
        credibility=0.93,
        tier=0,
        languages=["en"],
        rss_url="https://newschecker.in/feed/",
        is_fact_checker=True,
    ),
    SourceConfig(
        key="newschecker_hi",
        name="Newschecker Hindi",
        credibility=0.93,
        tier=0,
        languages=["hi"],
        rss_url="https://newschecker.in/hi/feed/",
        is_fact_checker=True,
    ),
    SourceConfig(
        key="factcrescendo_en",
        name="Fact Crescendo",
        credibility=0.94,
        tier=0,
        languages=["en"],
        rss_url="https://english.factcrescendo.com/feed/",
        is_fact_checker=True,
    ),
    SourceConfig(
        key="factcrescendo_ta",
        name="Fact Crescendo Tamil",
        credibility=0.94,
        tier=0,
        languages=["ta"],
        rss_url="https://tamil.factcrescendo.com/feed/",
        is_fact_checker=True,
    ),
    SourceConfig(
        key="factcrescendo_mr",
        name="Fact Crescendo Marathi",
        credibility=0.94,
        tier=0,
        languages=["mr"],
        rss_url="https://marathi.factcrescendo.com/feed/",
        is_fact_checker=True,
    ),
    SourceConfig(
        key="factcrescendo_gu",
        name="Fact Crescendo Gujarati",
        credibility=0.94,
        tier=0,
        languages=["gu"],
        rss_url="https://gujarati.factcrescendo.com/feed/",
        is_fact_checker=True,
    ),
]


# ---------------------------------------------------------------------------
# Tier 1 — High credibility
# ---------------------------------------------------------------------------

TIER1_SOURCES: list[SourceConfig] = [
    SourceConfig(
        key="the_hindu",
        name="The Hindu",
        credibility=0.92,
        tier=1,
        languages=["en"],
        rss_url="https://www.thehindu.com/news/national/feeder/default.rss",
    ),
    SourceConfig(
        key="pti",
        name="PTI",
        credibility=0.90,
        tier=1,
        languages=["en"],
        rss_url="https://www.ptinews.com/feed/",  # DEAD (serves HTML SPA shell, no RSS) — checked 2026-08-18, no working alt found
    ),
    SourceConfig(
        key="indian_express",
        name="Indian Express",
        credibility=0.88,
        tier=1,
        languages=["en"],
        rss_url="https://indianexpress.com/section/india/feed/",
    ),
    SourceConfig(
        key="ndtv",
        name="NDTV",
        credibility=0.82,
        tier=1,
        languages=["en", "hi"],
        rss_url="https://feeds.feedburner.com/ndtvnews-top-stories",
    ),
    SourceConfig(
        key="ani",
        name="ANI",
        credibility=0.80,
        tier=1,
        languages=["en"],
        rss_url="https://aninews.in/rss/",  # DEAD (HTTP 404) — checked 2026-08-18, no working alt found
    ),
]


# ---------------------------------------------------------------------------
# Tier 1.5 — Government fact-checker (signal only, NOT a Tier 0 override)
# ---------------------------------------------------------------------------

TIER1_5_SOURCES: list[SourceConfig] = [
    SourceConfig(
        key="pib_factcheck",
        name="PIB Fact Check",
        credibility=0.78,
        tier=1,                    # stored as tier=1 in DB; is_government=True prevents override elevation
        languages=["en", "hi"],
        rss_url="https://pib.gov.in/RssMain.aspx?ModId=6&Lang=1&Regid=3",
        is_fact_checker=False,     # NOT a fact-checker by this platform's definition
        is_government=True,        # must never be treated as a Tier 0 hard override
    ),
]


# ---------------------------------------------------------------------------
# Tier 2 — Moderate credibility (mainstream + regional)
# ---------------------------------------------------------------------------

TIER2_SOURCES: list[SourceConfig] = [
    SourceConfig(key="hindustan_times", name="Hindustan Times", credibility=0.74, tier=2,
                 languages=["en"], rss_url="https://www.hindustantimes.com/feeds/rss/india-news/rssfeed.xml"),  # was /rss/topnews/rssfeed.xml (dead, serves HTML) — fixed 2026-08-18
    SourceConfig(key="times_of_india", name="Times of India", credibility=0.72, tier=2,
                 languages=["en"], rss_url="https://timesofindia.indiatimes.com/rssfeeds/296589292.cms"),
    SourceConfig(key="india_today", name="India Today", credibility=0.70, tier=2,
                 languages=["en", "hi"], rss_url="https://www.indiatoday.in/rss/home"),
    SourceConfig(key="dainik_bhaskar", name="Dainik Bhaskar", credibility=0.65, tier=2,
                 languages=["hi"], rss_url="https://www.bhaskar.com/rss-feed/1062/"),  # DEAD (HTTP 500) — checked 2026-08-18, no working alt found
    SourceConfig(key="aaj_tak", name="Aaj Tak", credibility=0.62, tier=2,
                 languages=["hi"], rss_url="https://aajtak.intoday.in/rss/"),
    # Regional sources — weak-coverage languages (story presence + disagreement detection)
    SourceConfig(key="anandabazar", name="Anandabazar Patrika", credibility=0.62, tier=2,
                 languages=["bn"], rss_url="https://www.anandabazar.com/rss.xml"),  # DEAD (HTTP 403, bot-blocked) — checked 2026-08-18
    SourceConfig(key="thinanthi", name="Thinanthi", credibility=0.60, tier=2,
                 languages=["ta"], rss_url="https://www.thinanthi.com/rss.xml"),  # DEAD (domain does not resolve) — checked 2026-08-18
    SourceConfig(key="eenadu", name="Eenadu", credibility=0.60, tier=2,
                 languages=["te"], rss_url="https://www.eenadu.net/rss"),  # DEAD (serves HTML, no RSS) — checked 2026-08-18, no working alt found
    SourceConfig(key="sakshi", name="Sakshi", credibility=0.60, tier=2,
                 languages=["te"], rss_url="https://www.sakshi.com/rss.xml"),
    SourceConfig(key="loksatta", name="Loksatta", credibility=0.60, tier=2,
                 languages=["mr"], rss_url="https://www.loksatta.com/rss/latestnews.xml"),  # DEAD (HTTP 404) — checked 2026-08-18, no working alt found
    SourceConfig(key="divya_bhaskar", name="Divya Bhaskar", credibility=0.60, tier=2,
                 languages=["gu"], rss_url="https://www.divyabhaskar.co.in/rss/"),  # DEAD (serves HTML, no RSS) — checked 2026-08-18, no working alt found
    SourceConfig(key="tribune_india", name="Tribune India", credibility=0.60, tier=2,
                 languages=["pa", "en"], rss_url="https://www.tribuneindia.com/rss/feed"),  # DEAD (HTTP 403, bot-blocked) — checked 2026-08-18
]


# ---------------------------------------------------------------------------
# Tier 3 — Low credibility / social (virtual entries, not real RSS feeds)
# ---------------------------------------------------------------------------

TIER3_SOURCES: list[SourceConfig] = [
    SourceConfig(key="whatsapp_forward", name="WhatsApp Forward",   credibility=0.15, tier=3, languages=["en", "hi"]),
    SourceConfig(key="unknown_fb_page",  name="Unknown FB Page",    credibility=0.20, tier=3, languages=["en", "hi"]),
    SourceConfig(key="unverified_twitter", name="Unverified Twitter", credibility=0.30, tier=3, languages=["en", "hi"]),
]


# ---------------------------------------------------------------------------
# Unified registry and lookup helpers
# ---------------------------------------------------------------------------

ALL_SOURCES: list[SourceConfig] = (
    TIER0_SOURCES + TIER1_SOURCES + TIER1_5_SOURCES + TIER2_SOURCES + TIER3_SOURCES
)

SOURCE_REGISTRY: dict[str, SourceConfig] = {s.key: s for s in ALL_SOURCES}

RSS_SOURCES: list[SourceConfig] = [s for s in ALL_SOURCES if s.rss_url]


def get_source(key: str) -> SourceConfig:
    """Look up a source by key; raises KeyError if not found."""
    return SOURCE_REGISTRY[key]


def is_tier0_override_eligible(source: SourceConfig) -> bool:
    """
    True only for genuine Tier 0 fact-checkers.
    PIB Fact Check (is_government=True) is explicitly excluded.
    """
    return source.tier == 0 and source.is_fact_checker and not source.is_government
