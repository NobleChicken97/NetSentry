"""
Query-time contradiction guard for /v1/check submissions.

A sentence embedder (paraphrase-multilingual-MiniLM) maps "X happened" and
"X did not happen" to nearly the same vector (measured cosine 0.8444 for the
electoral-bonds case). Similarity alone therefore cannot tell a paraphrase from
a direct contradiction, and a negation was being merged into the verified
story's cluster and inheriting its REAL verdict.

This module deliberately implements a NARROW deterministic guard, not a general
NLI model: it fires only when a claim contains an explicit negation cue AND
shares most of its vocabulary with the reference text. That combination is
what makes an inversion safe to assert. No new model is downloaded.
"""

from __future__ import annotations

import re
import unicodedata

# English negation cues — word forms and contractions. Matched as whole words.
_ENGLISH_NEGATIONS = (
    "not", "no", "never", "none", "neither", "nor", "without",
    "cannot", "cant", "dont", "doesnt", "didnt", "isnt", "arent",
    "wasnt", "werent", "wont", "wouldnt", "shouldnt", "hasnt",
    "havent", "hadnt", "couldnt", "cannot",
)

# Indic-language negation markers. These scripts do not use word boundaries
# the way Latin text does, so they are matched as substrings.
_INDIC_NEGATIONS = (
    "नहीं", "नाही",                         # Hindi / Marathi
    "இல்லை", "இல்லாத",                     # Tamil
    "లేదు", "లేని",                         # Telugu
    "নয়",                                  # Bengali
    "નહીં", "નહિ",                          # Gujarati
    "ਨਹੀਂ",                                # Punjabi
    "نہیں",                                 # Urdu
)
# Deliberately excluded: Hindi "ना" and Bengali "না". They are substrings of
# the ordinary word "नाम"/"নাম" ("name"), and substring matching would flag
# affirmative claims as negations. Recall is sacrificed for precision.

_WORD_RE = re.compile(r"\w+", re.UNICODE)

# Stopwords would inflate overlap between unrelated claims ("the", "of", ...).
_STOPWORDS = frozenset(
    ["the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "as", "at", "by", "from", "is", "was", "were", "be", "been", "has", "have", "had", "did", "does", "do", "will", "would", "should", "can", "could", "it", "this", "that", "not", "no", "never"]
)

# Measured on the reported HTTP case: the claim is the short title-only text
# built by api/routes/check.py:161-172. Its Jaccard against the full reference
# is only 0.192, but 5 of its 6 content tokens (83%) appear in the reference.
# Containment is the right signal for a short claim against a longer article.
# Measured controls: unrelated claim = 0.00; "about cricket" = 0.50. 0.60
# separates the real contradiction from those with a clear margin.
_MIN_CLAIM_COVERAGE = 0.60


def _tokens(text: str) -> set[str]:
    normalized = unicodedata.normalize("NFKC", text).lower()
    return set(_WORD_RE.findall(normalized))


def has_negation_cue(text: str) -> bool:
    """True when the text explicitly denies something, in English or Indic."""
    normalized = unicodedata.normalize("NFKC", text).lower()
    # Apostrophes in contractions are normalised away ("didn't" → "didnt").
    squashed = normalized.replace("'", "").replace("\u2019", "")
    words = set(_WORD_RE.findall(squashed))
    if words & set(_ENGLISH_NEGATIONS):
        return True
    return any(cue in normalized for cue in _INDIC_NEGATIONS)


def token_jaccard(a: str, b: str) -> float:
    """Vocabulary overlap between two texts, 0.0–1.0 (kept for diagnostics)."""
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def claim_coverage(claim: str, reference: str) -> float:
    """
    Fraction of the claim's content tokens that also appear in the reference.

    Unlike Jaccard this is asymmetric: a short /v1/check claim against a long
    seeded article scores high when it is plainly about the same proposition,
    while unrelated claims score near zero.
    """
    claim_tokens = _tokens(claim) - _STOPWORDS
    reference_tokens = _tokens(reference) - _STOPWORDS
    if not claim_tokens:
        return 0.0
    return len(claim_tokens & reference_tokens) / len(claim_tokens)


def detect_contradiction(claim: str, reference: str) -> bool:
    """
    True when `claim` is a direct negation of `reference`.

    All three conditions must hold:
    1. an explicit negation cue in the claim,
    2. NO negation cue in the reference (otherwise a faithful paraphrase of a
       verified-true negative headline, e.g. "court did not reject the plea",
       would be mistaken for a contradiction), and
    3. high coverage of the claim's content vocabulary by the reference.

    This is intentionally conservative — it abstains on paraphrases, debunk
    framing, and merely related stories.
    """
    return (
        has_negation_cue(claim)
        and not has_negation_cue(reference)
        and claim_coverage(claim, reference) >= _MIN_CLAIM_COVERAGE
    )
