"""
Text normalisation shared by the cluster-matching path.

Sentence embedders are sensitive to surface form: shouting a headline
("SUPREME COURT UPHOLDS ...!!!") measurably lowers its cosine against the
same headline written normally, enough to fall under the /v1/check cluster
match threshold and score a duplicate as an unrelated, evidence-free claim.

Normalising both sides before embedding removes that artefact without
touching the words: Unicode compatibility folding, case folding, and
stripping punctuation/extra whitespace. Word identity is preserved, so a
negation ("not") survives normalisation and is still caught by the
contradiction guard downstream.
"""

from __future__ import annotations

import re
import unicodedata

_NON_WORD_RE = re.compile(r"[^\w\s]+", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+", re.UNICODE)


def normalize_for_matching(text: str) -> str:
    """Canonical surface form used only for embedding/similarity, never output."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    words_only = _NON_WORD_RE.sub(" ", folded)
    return _WHITESPACE_RE.sub(" ", words_only).strip()
