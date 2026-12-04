"""
Language detection and RAG coverage classification for all incoming text.
Handles Hindi, English, Hinglish, and the six Indian script languages (bn/ta/te/mr/gu/pa).
Devanagari is shared by Hindi and Marathi, so those two are disambiguated by
Marathi-only evidence first and by an explicit language hint second.

India note: Hinglish (Hindi written in Latin script) is common on Twitter and
WhatsApp. Standard language detectors label it 'en' or 'und'. We apply a
script-presence heuristic to catch this and route it through the Hindi pipeline
(rag_language_coverage="strong"). Weak-coverage languages are tagged so the
confidence multiplier is applied downstream.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from config.settings import LANG_COVERAGE_MAP

logger = logging.getLogger(__name__)

# Unicode block ranges for Indian scripts
_DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")      # Hindi, Marathi
_BENGALI_RE     = re.compile(r"[ঀ-৿]")
_TAMIL_RE       = re.compile(r"[஀-௿]")
_TELUGU_RE      = re.compile(r"[ఀ-౿]")
_GUJARATI_RE    = re.compile(r"[઀-૿]")
_GURMUKHI_RE    = re.compile(r"[਀-੿]")     # Punjabi (Gurmukhi)

# Common Hindi function words romanised (Hinglish detection)
_HINGLISH_MARKERS = frozenset({
    "hai", "hain", "tha", "thi", "the", "nahi", "nahin", "kya", "kyun",
    "aur", "bhi", "toh", "to", "yeh", "ye", "woh", "wo", "mein", "main",
    "se", "ko", "ka", "ki", "ke", "par", "pe", "koi", "kuch", "sab",
    "bahut", "bohot", "abhi", "ab", "phir", "lekin", "isliye", "kyunki",
    "hoga", "hogi", "karo", "raha", "rahi", "rahe", "gaya", "gayi",
    "agar", "jab", "tab", "fir", "sirf", "acha", "accha", "bilkul",
})

# Marathi vs Hindi (both Devanagari). ळ (U+0933) is effectively Marathi-only,
# and Marathi uses function words/endings that Hindi does not. The markers are
# matched as WHOLE DEVANAGARI TOKENS, never as substrings: `की` legitimately
# occurs inside the Marathi word `चुकीची`, so substring counting misfires both
# directions.
_MARATHI_CHAR_RE = re.compile(r"[ळ]")
_MARATHI_MARKERS = (
    "आहे", "आहेत", "आहेस", "आणि", "मध्ये", "नाही", "साठी",
    "झाले", "झाला", "झाली", "त्यांनी", "यांनी", "प्रमाणे", "करून",
    "च्या", "होणार", "असल्याचा",
)

# Hindi-only function words, used to break the tie when a single Marathi marker
# appears (a genuine Marathi sentence can carry exactly one).
_HINDI_MARKERS = frozenset({
    "है", "हैं", "और", "में", "के", "की", "को", "ने", "का", "यह", "वह",
    "पर", "से", "लिए", "हुआ", "हुई", "किया", "बहुत", "नहीं", "था", "थी",
    "थे",
})

# Devanagari word tokens. U+0964/U+0965 (danda, double danda) sit INSIDE the
# U+0900-U+097F block, so they must be excluded explicitly: without that, a
# sentence-final "आहे।" tokenises to "आहे।", misses the marker, and the text
# falls through to the Hindi default. Same reason "." is not a token here.
_DEVANAGARI_TOKEN_RE = re.compile(r"[\u0900-\u0963\u0966-\u097F]+")

# Minimum script character ratio to declare a language from script presence
_SCRIPT_RATIO_THRESHOLD = 0.05


def _script_ratio(text: str, pattern: re.Pattern) -> float:
    matches = len(pattern.findall(text))
    total = len(text.replace(" ", ""))
    return matches / total if total else 0.0


def _is_hinglish(text: str) -> bool:
    """True if text has no Indian script but >= 3 Hindi romanisation markers."""
    has_script = any(
        _script_ratio(text, p) > 0.01
        for p in (_DEVANAGARI_RE, _BENGALI_RE, _TAMIL_RE, _TELUGU_RE, _GUJARATI_RE, _GURMUKHI_RE)
    )
    if has_script:
        return False
    tokens = set(text.lower().split())
    return len(tokens & _HINGLISH_MARKERS) >= 3


def _is_marathi(text: str) -> bool:
    """True if Devanagari text carries Marathi-only evidence.

    Token-based rather than substring-based: `की` legitimately occurs inside the
    Marathi word `चुकीची`, so substring counting misfires in both directions.
    """
    if _MARATHI_CHAR_RE.search(text):
        return True
    tokens = set(_DEVANAGARI_TOKEN_RE.findall(text))
    marathi_hits = len(tokens & set(_MARATHI_MARKERS))
    if marathi_hits >= 2:
        return True
    if marathi_hits == 1:
        # `कर` (= "tax" in Marathi, "do" in Hindi) and similar shared short
        # words must not veto a single genuine Marathi marker on their own.
        return len(tokens & _HINDI_MARKERS) < 2
    return False


def detect_language(text: str, hint: Optional[str] = None) -> str:
    """
    Detect the primary language of `text`.
    Returns ISO 639-1 code; "hi-Latn" for Hinglish.

    `hint` is a pre-existing code (e.g. from RSS feed or Twitter API) that is
    trusted unless it is "und" or obviously wrong (e.g. "en" on Devanagari text).
    Hindi and Marathi share Devanagari: Marathi-only markers are checked first,
    then an explicit "hi"/"mr" hint, and only then does it default to Hindi.
    """
    if not text:
        return hint or "en"

    # 1. Script presence — most reliable for Indian languages
    script_checks = [
        (_DEVANAGARI_RE, "hi"),
        (_BENGALI_RE,    "bn"),
        (_TAMIL_RE,      "ta"),
        (_TELUGU_RE,     "te"),
        (_GUJARATI_RE,   "gu"),
        (_GURMUKHI_RE,   "pa"),
    ]
    best_lang = None
    max_ratio = 0.0
    for pattern, lang in script_checks:
        ratio = _script_ratio(text, pattern)
        if ratio > max_ratio and ratio >= _SCRIPT_RATIO_THRESHOLD:
            max_ratio = ratio
            best_lang = lang

    if best_lang:
        # Devanagari is shared by Hindi and Marathi, so "hi" here is ambiguous.
        # Resolve it with Marathi-only evidence first, then an explicit hint,
        # and only then default to Hindi.
        if best_lang == "hi":
            if _is_marathi(text):
                return "mr"
            if hint:
                sub = hint.split("-")[0].lower()
                if sub in ("hi", "mr"):
                    return sub
        return best_lang

    # 2. Hinglish check (no Indian script, but Hindi romanisation markers present)
    if _is_hinglish(text):
        return "hi-Latn"

    # 3. Trust the hint if it is a known non-English Indian language
    if hint and hint not in ("und", "zxx", ""):
        normalised = hint.split("-")[0].lower()
        if normalised in LANG_COVERAGE_MAP:
            return normalised

    # 4. Fall back to English (or hint if provided and not "und")
    if hint and hint not in ("und", "zxx"):
        return hint.split("-")[0].lower()

    return "en"


def get_coverage(language: str) -> str:
    """Return the RAG coverage tier for the given language code."""
    return LANG_COVERAGE_MAP.get(language, "none")


def annotate_language(
    text: str,
    hint: Optional[str] = None,
) -> tuple[str, str]:
    """
    Convenience function: returns (language, rag_language_coverage).
    Used by fetcher.py and pipeline.py to tag NewsItems.
    """
    lang = detect_language(text, hint)
    coverage = get_coverage(lang)
    return lang, coverage
