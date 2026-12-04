"""
Regression test for the query-time negation bug (user-reported 2026-11-28).

Uses the REAL multilingual MiniLM embeddings so the reproduction matches the
measured production condition: cosine(original, negated) = 0.8444, which is
above CHECK_MATCH_SIMILARITY_THRESHOLD (0.70) and below the RAG high band.

Seed a verified true story, then submit its direct negation. The negation is a
FALSE claim; it must not be merged into the verified cluster, and it must not
inherit the seed's REAL verdict.
"""

from __future__ import annotations

import pytest

import pipeline
from nlp.multilingual_embedder import cosine_similarity
from tests.conftest import make_item


@pytest.fixture
def isolated_clusters():
    """Fresh cluster state for every test — no cross-test contamination."""
    saved_items = dict(pipeline._cluster_items)
    saved_centroids = dict(pipeline._cluster_centroids)
    pipeline._cluster_items.clear()
    pipeline._cluster_centroids.clear()
    yield
    pipeline._cluster_items.clear()
    pipeline._cluster_centroids.clear()
    pipeline._cluster_items.update(saved_items)
    pipeline._cluster_centroids.update(saved_centroids)


@pytest.fixture
def real_embeddings(monkeypatch):
    """
    Override the autouse deterministic stub with the genuine cached MiniLM.
    pipeline.embed_single resolves module-level embed_texts at call time, so
    replacing it here restores production embedding behaviour.
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    async def real_embed(texts: list[str]):
        return [v.tolist() for v in model.encode(texts, show_progress_bar=False)]

    monkeypatch.setattr("nlp.multilingual_embedder.embed_texts", real_embed)


ORIGINAL_TITLE = "Supreme Court upholds electoral bonds judgment"
ORIGINAL_CONTENT = (
    "The Supreme Court of India has upheld its earlier judgment striking down "
    "the electoral bonds scheme as unconstitutional. The Hindu and NDTV "
    "confirmed the ruling."
)
NEGATED_TITLE = "Supreme Court did NOT uphold electoral bonds judgment"
NEGATED_CONTENT = (
    "The Supreme Court of India has NOT upheld its earlier judgment on the "
    "electoral bonds scheme. The ruling was overturned."
)


def test_contradiction_guard_is_narrow():
    """The guard must abstain on paraphrases, unrelated claims and affirmative Indic text."""
    from nlp.contradiction import detect_contradiction

    reference = f"{ORIGINAL_TITLE} {ORIGINAL_CONTENT}"
    assert detect_contradiction(NEGATED_TITLE, reference)
    assert not detect_contradiction(ORIGINAL_TITLE, reference)  # no negation cue
    assert not detect_contradiction("RBI cuts repo rate to 6.5 percent", reference)
    assert not detect_contradiction("Supreme Court did not upholds anything about cricket", reference)

    # Reviewer finding 1: a verified-true NEGATIVE reference must not be
    # mistaken for a positive one — a faithful paraphrase is TRUE, not FAKE.
    negative_reference = "Fact check: the court did not reject the plea filed by the petitioner"
    assert not detect_contradiction("The court did not reject the plea", negative_reference)
    assert not detect_contradiction("The court did not reject the petition", negative_reference)

    # Reviewer finding 2: short Indic negation strings are substrings of the
    # ordinary word "नाम"/"নাম" ("name"). Those claims must stay untouched.
    assert not detect_contradiction("राम का नाम बताया", "राम का नाम बताया गया था")
    assert not detect_contradiction("নাম প্রকাশ করা হয়েছে", "নাম প্রকাশ করা হয়েছে")


@pytest.mark.asyncio
async def test_real_embeddings_put_negation_inside_match_threshold(real_embeddings):
    """Guard the precondition: the measured bug is driven by real vectors."""
    from nlp.multilingual_embedder import embed_texts

    vectors = await embed_texts(
        [f"{ORIGINAL_TITLE} {ORIGINAL_CONTENT[:200]}",
         f"{NEGATED_TITLE} {NEGATED_CONTENT[:200]}"]
    )
    sim = cosine_similarity(vectors[0], vectors[1])
    assert sim >= pipeline.CHECK_MATCH_SIMILARITY_THRESHOLD, (
        f"Expected real embeddings to exceed the cluster threshold, got {sim:.4f}"
    )
    assert sim < 0.92, f"Expected the pair to stay below the RAG high band, got {sim:.4f}"


@pytest.mark.asyncio
async def test_negated_true_story_is_fake_not_inherited_real(isolated_clusters, real_embeddings):
    """User's exact case: 'SC upholds...' (real) vs 'SC did NOT uphold...' (fake)."""
    original = make_item(
        title=ORIGINAL_TITLE,
        content=ORIGINAL_CONTENT,
        source_key="the_hindu",
        source_name="The Hindu",
        source_credibility=0.92,
        source_tier=1,
        language="en",
        label="real",
    )
    negated = make_item(
        title=NEGATED_TITLE,
        # /v1/check sets both title and content to the submitted text verbatim.
        content=NEGATED_TITLE,
        source_key="unverified_twitter",
        source_name="Unverified Twitter",
        source_credibility=0.30,
        source_tier=3,
        language="en",
        label=None,
    )

    original_result = await pipeline.process_item(original)
    negated_result = await pipeline.process_item(negated)

    assert original_result.label == "REAL"

    # A contradictory claim must never be merged into the verified story's cluster...
    assert negated_result.cluster_id != original_result.cluster_id, (
        "Negated claim was merged into the original story's cluster — its "
        "verdict is inherited instead of being judged on its own claim."
    )

    # ...and since it contradicts a verified true story, it must be FAKE.
    assert negated_result.label == "FAKE", (
        f"Expected the negated claim to be FAKE, got {negated_result.label} "
        f"(score={negated_result.final_score:.4f}, "
        f"fact_checker_verdict={negated_result.fact_checker_verdict})."
    )
    assert negated_result.fact_checker_verdict is None  # no fabricated fact-check provenance
    assert negated_result.contradiction_flip is True


@pytest.mark.asyncio
async def test_repeat_negated_submission_stays_fake(isolated_clusters, real_embeddings):
    """Reviewer finding 3: the same claim must not flip to REAL on a second call."""
    original = make_item(
        title=ORIGINAL_TITLE,
        content=ORIGINAL_CONTENT,
        source_key="the_hindu",
        source_name="The Hindu",
        source_credibility=0.92,
        source_tier=1,
        language="en",
        label="real",
    )
    negated = make_item(
        title=NEGATED_TITLE,
        content=NEGATED_TITLE,
        source_key="unverified_twitter",
        source_name="User submission",
        source_credibility=0.30,
        source_tier=3,
        language="en",
        label=None,
    )
    await pipeline.process_item(original)
    first = await pipeline.process_item(negated)
    second = await pipeline.process_item(negated)
    assert first.label == "FAKE" and second.label == "FAKE", (
        f"Repeat submission verdict changed: {first.label} → {second.label}"
    )


@pytest.mark.asyncio
async def test_truncated_word_does_not_create_false_negation(isolated_clusters, real_embeddings):
    """A 200-char cut inside a word must not manufacture a negation cue.

    Story 7 ("ISRO successfully launches Chandrayaan-4 mission") ends with
    "...launch was nominal."; the 200-char title slice ends at "no". The
    guard concatenated that truncated title with the full content and saw
    the standalone word "no", forcing an exact, non-negated submission to
    FAKE. The guard must read untruncated text.
    """
    from run import DEMO_STORIES

    story = DEMO_STORIES[7]
    seed = make_item(
        title=story["title"],
        content=story["content"],
        source_key=story["source_key"],
        source_name=story["source_name"],
        source_credibility=story["source_credibility"],
        source_tier=story["source_tier"],
        language=story["language"],
        label=story["label"],
    )
    exact = make_item(
        title=f"{story['title']} {story['content']}"[:200],
        content=f"{story['title']} {story['content']}",
        source_key="unverified_twitter",
        source_name="User submission",
        source_credibility=0.30,
        source_tier=3,
        language="en",
        label=None,
    )

    seed_result = await pipeline.process_item(seed)
    exact_result = await pipeline.process_item(exact)

    assert seed_result.label == "REAL"
    assert exact_result.label != "FAKE", (
        "Exact, non-negated submission was forced FAKE by a negation cue "
        "manufactured by the 200-char title truncation."
    )
    assert exact_result.cluster_id == seed_result.cluster_id, (
        "Exact submission was split into a fresh cluster by the false guard."
    )
