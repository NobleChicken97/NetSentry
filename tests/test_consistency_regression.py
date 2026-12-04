"""
Regression tests for the /v1/check consistency failures found in the 63-case
live matrix (2026-11-30).

Each test seeds one story, submits one small deviation, and asserts that the
verdict follows the story's meaning rather than the surface form of the text.
Real MiniLM embeddings are used so the thresholds are the production ones.
"""

from __future__ import annotations

import pytest

import pipeline
from tests.conftest import make_item


@pytest.fixture
def real_embeddings(monkeypatch):
    # Function scoped so it runs AFTER conftest.py's autouse deterministic
    # embedder stub — the production thresholds depend on the real vectors.
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    async def real_embed(texts: list[str]):
        return [v.tolist() for v in model.encode(texts, show_progress_bar=False)]

    monkeypatch.setattr("nlp.multilingual_embedder.embed_texts", real_embed)


@pytest.fixture
def isolated_clusters():
    saved_items = dict(pipeline._cluster_items)
    saved_centroids = dict(pipeline._cluster_centroids)
    pipeline._cluster_items.clear()
    pipeline._cluster_centroids.clear()
    yield
    pipeline._cluster_items.clear()
    pipeline._cluster_centroids.clear()
    pipeline._cluster_items.update(saved_items)
    pipeline._cluster_centroids.update(saved_centroids)


def _user_item(text: str):
    return make_item(
        title=text[:200],
        content=text,
        source_key="unverified_twitter",
        source_name="User submission",
        source_credibility=0.30,
        source_tier=3,
        language="en",
        label=None,
    )


REAL_TITLE = "Supreme Court upholds electoral bonds judgment"
REAL_CONTENT = (
    "In a landmark verdict, the Supreme Court upheld the electoral bonds "
    "scheme as constitutional, The Hindu reported."
)


def _real_seed():
    return make_item(
        title=REAL_TITLE, content=REAL_CONTENT,
        source_key="the_hindu", source_name="The Hindu",
        source_credibility=0.92, source_tier=1, language="en", label="real",
    )


@pytest.mark.asyncio
async def test_shouting_duplicate_matches_the_original_story(isolated_clusters, real_embeddings):
    """ALL CAPS + '!!!' must not turn a known real story into a fresh claim."""
    await pipeline.process_item(_real_seed())
    result = await pipeline.process_item(
        _user_item("SUPREME COURT UPHOLDS ELECTORAL BONDS JUDGMENT!!!")
    )
    assert result.label == "REAL", (
        f"Shouting duplicate scored {result.label} ({result.final_score:.3f})"
    )


@pytest.mark.asyncio
async def test_affirmative_after_negation_does_not_inherit_the_flip(
    isolated_clusters, real_embeddings
):
    """A negation must not poison the cluster for later affirmative duplicates."""
    await pipeline.process_item(_real_seed())
    negated = await pipeline.process_item(
        _user_item("Supreme Court did not uphold electoral bonds judgment")
    )
    affirmative = await pipeline.process_item(_user_item(REAL_TITLE))
    assert negated.label == "FAKE"
    assert affirmative.label == "REAL", (
        f"Affirmative duplicate inherited the flipped cluster: "
        f"{affirmative.label} ({affirmative.final_score:.3f}, "
        f"cluster={affirmative.cluster_id}, negation={negated.cluster_id})"
    )
    assert affirmative.cluster_id != negated.cluster_id


@pytest.mark.asyncio
async def test_hindi_negation_is_caught(isolated_clusters, real_embeddings):
    title = "भारत ने चंद्रयान-4 का सफल प्रक्षेपण किया"
    await pipeline.process_item(make_item(
        title=title, content=title,
        source_key="the_hindu", source_name="The Hindu",
        source_credibility=0.92, source_tier=1, language="hi", label="real",
    ))
    result = await pipeline.process_item(
        _user_item("भारत ने चंद्रयान-4 का सफल प्रक्षेपण नहीं किया")
    )
    assert result.label == "FAKE", f"Hindi negation scored {result.label}"


@pytest.mark.asyncio
async def test_negating_a_verified_debunk_is_real(isolated_clusters, real_embeddings):
    """'Vaccine has no microchip' states the fact a verified debunk established."""
    await pipeline.process_item(make_item(
        title="Vaccine contains 5G microchip - BOOM Live debunks viral hoax",
        content=(
            "A widely shared message falsely claims COVID-19 vaccines contain "
            "5G microchips that track citizens. BOOM Live has investigated and "
            "debunked this as fabricated misinformation."
        ),
        source_key="boom_en", source_name="BOOM Live",
        source_credibility=0.96, source_tier=0, language="en", label="fake",
    ))
    result = await pipeline.process_item(
        _user_item("Vaccine does not contain 5G microchip")
    )
    assert result.label == "REAL", (
        f"Negated debunk scored {result.label} ({result.final_score:.3f})"
    )


@pytest.mark.asyncio
async def test_exact_fake_seed_label_drives_a_fake_verdict(isolated_clusters, real_embeddings):
    """Source weight alone cannot flag a tier-3 fake seed; the label must carry."""
    title = "NASA confirms alien city discovered on the Moon, images leaked"
    await pipeline.process_item(make_item(
        title=title,
        content=(
            "Viral posts claim leaked NASA photos show a lunar city. The images "
            "are digital art from 2021; no space agency has made such an announcement."
        ),
        source_key="unknown_fb_page", source_name="Unknown FB Page",
        source_credibility=0.20, source_tier=3, language="en", label="fake",
    ))
    result = await pipeline.process_item(_user_item(title))
    assert result.label == "FAKE", (
        f"Exact fake duplicate scored {result.label} ({result.final_score:.3f})"
    )


@pytest.mark.asyncio
async def test_novel_claim_without_evidence_is_not_real(isolated_clusters, real_embeddings):
    await pipeline.process_item(_real_seed())
    result = await pipeline.process_item(
        _user_item("Parliament passes the new data protection bill")
    )
    assert result.label == "UNVERIFIED", (
        f"Novel claim scored {result.label} ({result.final_score:.3f})"
    )


@pytest.mark.asyncio
async def test_typo_and_permutation_stay_real(isolated_clusters, real_embeddings):
    await pipeline.process_item(_real_seed())
    for text in (
        "Supreme Court upholds electoral bonds judgement",
        "Electoral bonds judgment upheld by Supreme Court",
    ):
        result = await pipeline.process_item(_user_item(text))
        assert result.label == "REAL", (
            f"'{text}' scored {result.label} ({result.final_score:.3f})"
        )


@pytest.mark.asyncio
async def test_similar_wording_keeps_known_label(isolated_clusters, real_embeddings):
    """A near-duplicate that joins a labelled cluster must keep that label."""
    await pipeline.process_item(make_item(
        title="ISRO successfully launches Chandrayaan-4 mission",
        content=(
            "The Indian Space Research Organisation successfully launched the "
            "Chandrayaan-4 lunar mission from Sriharikota."
        ),
        source_key="ndtv", source_name="NDTV",
        source_credibility=0.82, source_tier=1, language="en", label="real",
    ))
    result = await pipeline.process_item(
        _user_item("Chandrayaan-4 mission successfully launched by ISRO")
    )
    assert result.label == "REAL", (
        f"Near-duplicate scored {result.label} ({result.final_score:.3f})"
    )


@pytest.mark.asyncio
async def test_unrelated_similar_story_does_not_inherit_label(isolated_clusters, real_embeddings):
    """Cosine 0.709 between two different Hindi stories must not merge them."""
    await pipeline.process_item(make_item(
        title="कुंभ में भगदड़ की पुरानी तस्वीर हालिया बताकर वायरल",
        content=(
            "ऑल्टन्यूज़ की पड़ताल में सामने आया कि कुंभ भगदड़ की बताकर "
            "शेयर हो रही तस्वीर कई साल पुरानी है।"
        ),
        source_key="altnews_hi", source_name="AltNews Hindi",
        source_credibility=0.95, source_tier=0, language="hi", label="fake",
    ))
    result = await pipeline.process_item(make_item(
        title="इसरो का गगनयान मिशन अंतिम चरण में",
        content=(
            "इसरो के मानव अंतरिक्ष मिशन गगनयान की तैयारियां अंतिम चरण में हैं। "
            "अंतरिक्ष एजेंसी ने प्रगति रिपोर्ट जारी की है।"
        ),
        source_key="the_hindu", source_name="The Hindu",
        source_credibility=0.92, source_tier=1, language="hi", label="real",
    ))
    assert result.label != "FAKE", (
        f"Unrelated story inherited a fake label: {result.label} ({result.final_score:.3f})"
    )


@pytest.mark.asyncio
async def test_repeated_novel_claim_stays_unverified(isolated_clusters, real_embeddings):
    """The no-evidence gate must survive later wording of the same novel claim."""
    first = await pipeline.process_item(
        _user_item("Parliament passes the new data protection bill")
    )
    second = await pipeline.process_item(
        _user_item("parliament passes the new data protection bill")
    )
    third = await pipeline.process_item(
        _user_item("New data protection bill passed by Parliament")
    )
    assert [r.label for r in (first, second, third)] == ["UNVERIFIED"] * 3


@pytest.mark.asyncio
async def test_labelled_cluster_wins_over_negation_created_cluster(isolated_clusters, real_embeddings):
    """Later wordings must not inherit a fresh user cluster's no-evidence verdict."""
    await pipeline.process_item(make_item(
        title="WhatsApp forward: government giving Rs 50,000 to every woman, apply now",
        content=(
            "A viral message links to a fake application form harvesting bank "
            "details. PIB Fact Check flagged the scheme as non-existent."
        ),
        source_key="unverified_twitter", source_name="User submission",
        source_credibility=0.30, source_tier=3, language="en", label="fake",
    ))
    results = []
    for text in (
        "WhatsApp forward: government giving Rs 50,000 to every woman, apply now",
        "Government is not giving Rs 50,000 to every woman",
        "whatsapp forward: government giving rs 50,000 to every woman, apply now",
    ):
        results.append(await pipeline.process_item(_user_item(text)))
    assert [r.label for r in results] == ["FAKE", results[1].label, "FAKE"], (
        [(r.label, round(r.final_score, 3)) for r in results]
    )
