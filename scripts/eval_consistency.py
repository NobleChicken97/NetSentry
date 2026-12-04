"""Deterministic wording-consistency baseline for NetSentry.

Measures how often a small wording deviation from a pre-seeded demo story
changes the verdict returned by the real /v1/check scoring path.

This script is measurement-only: it does not change application source, does
not train anything, and restores pipeline cluster state after every case.

Run with:
    .venv311\\Scripts\\python.exe scripts\\eval_consistency.py
"""

from __future__ import annotations

# Must be set before anything can import sentence_transformers (including the
# lazy import inside nlp/multilingual_embedder.py) so no network fetch occurs.
import os

os.environ["HF_HUB_OFFLINE"] = "1"

import asyncio
import copy
import hashlib
import json
import logging
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pipeline
from nlp.multilingual_embedder import cosine_similarity, embed_single
from run import DEMO_STORIES
from sources.fetcher import NewsItem

RNG_SEED = 20261130
random.seed(RNG_SEED)
logging.getLogger().setLevel(logging.WARNING)

CATEGORIES = ("exact", "synonym", "typo", "deletion", "reorder", "number_date")
ORACLE_CATEGORIES = frozenset(c for c in CATEGORIES if c != "number_date")
SYNONYMS = {
    "upholds": "approves",
    "launches": "blasts",
    "confirmed": "verified",
    "struck": "hit",
}

JSONL_PATH = ROOT / "data" / "heldout" / "consistency_baseline.jsonl"
DOC_PATH = ROOT / "data" / "processed" / "consistency-baseline.md"


# ---------------------------------------------------------------------------
# Deterministic perturbations (one at a time, first applicable target only)
# ---------------------------------------------------------------------------

def _synonym(title: str, content: str) -> tuple[str, str] | None:
    """Replace the first mapped word in the content; skip if no map hit."""
    parts = re.split(r"(\W+)", content)
    for i, token in enumerate(parts):
        if token.lower() in SYNONYMS:
            replacement = SYNONYMS[token.lower()]
            if token.isupper():
                replacement = replacement.upper()
            elif token[:1].isupper():
                replacement = replacement.capitalize()
            parts[i] = replacement
            return title, "".join(parts)
    return None


def _typo(title: str, content: str) -> tuple[str, str] | None:
    """Swap two adjacent letters in the first eligible title word."""
    words = title.split(" ")
    for i, word in enumerate(words):
        if len(word) >= 3 and word[1].isalpha() and word[2].isalpha():
            swapped = list(word)
            swapped[1], swapped[2] = swapped[2], swapped[1]
            words[i] = "".join(swapped)
            return " ".join(words), content
    return None


def _deletion(title: str, content: str) -> tuple[str, str] | None:
    """Delete the first title word that has at least three letters."""
    words = title.split()
    for i, word in enumerate(words):
        if sum(1 for ch in word if ch.isalpha()) >= 3:
            del words[i]
            return " ".join(words), content
    return None


def _reorder(title: str, content: str) -> tuple[str, str] | None:
    """Swap the first two words of the title."""
    words = title.split()
    if len(words) < 2:
        return None
    words[0], words[1] = words[1], words[0]
    return " ".join(words), content


def _number_date(text: str) -> str:
    """Change the first ASCII digit, else append a wrong year phrase."""
    for i, ch in enumerate(text):
        if ch in "0123456789":
            return text[:i] + str((int(ch) + 1) % 10) + text[i + 1 :]
    return text + " in 2019"


def _norm(label: object) -> str | None:
    return None if label is None else str(label).strip().lower()


def _md(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _fmt_pct(numerator: int, denominator: int) -> str:
    return f"{(100.0 * numerator / denominator):.2f}%" if denominator else "n/a"


async def run() -> None:
    JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    skipped: Counter[str] = Counter()

    for story_index, story in enumerate(DEMO_STORIES):
        title = story["title"]
        content = story["content"]
        seed_text = f"{title} {content}"  # exactly what /v1/check receives as `text`
        seed_label = _norm(story.get("label"))

        variants: list[tuple[str, str, str]] = [("exact", title, content)]
        for category, fn in (
            ("synonym", _synonym),
            ("typo", _typo),
            ("deletion", _deletion),
            ("reorder", _reorder),
        ):
            variant = fn(title, content)
            if variant is None:
                skipped[category] += 1
            else:
                variants.append((category, variant[0], variant[1]))
        variants.append(("number_date", title, content))

        for category, variant_title, variant_content in variants:
            perturbed_text = (
                _number_date(seed_text)
                if category == "number_date"
                else f"{variant_title} {variant_content}"
            )

            saved_items = copy.deepcopy(pipeline._cluster_items)
            saved_centroids = copy.deepcopy(pipeline._cluster_centroids)
            try:
                # Isolate this case: no centroid left by a previous case can
                # match it, so every verdict is produced from a fresh cluster.
                pipeline._cluster_items.clear()
                pipeline._cluster_centroids.clear()

                # Mirrors api/routes/check.py::check_claim for user submissions.
                item = NewsItem(
                    id=hashlib.sha256(f"check:{perturbed_text}".encode()).hexdigest()[:16],
                    title=perturbed_text[:200],
                    content=perturbed_text,
                    url="",
                    source_key="unverified_twitter",
                    source_name="User submission",
                    source_credibility=0.30,
                    source_tier=3,
                    published_at=datetime.now(timezone.utc),
                    language="en",  # body.lang is absent -> check.py default
                )
                result = await pipeline.process_item(item)

                seed_vec = await embed_single(seed_text)
                perturbed_vec = await embed_single(perturbed_text)
                cosine = (
                    cosine_similarity(seed_vec, perturbed_vec)
                    if seed_vec is not None and perturbed_vec is not None
                    else None
                )
            finally:
                pipeline._cluster_items.clear()
                pipeline._cluster_items.update(saved_items)
                pipeline._cluster_centroids.clear()
                pipeline._cluster_centroids.update(saved_centroids)

            # Consistency is invariance to wording, NOT agreement with the
            # editorial seed label: /v1/check receives an untrusted tier-3
            # submission, which legitimately differs from a trusted seed.
            # The oracle is the verdict for the EXACT user submission of this
            # same story, filled in after all variants have been scored.
            consistent = False
            flipped = False
            oracle_status = "pending_reference"

            rows.append(
                {
                    "case_id": f"{story_index:02d}-{category}",
                    "story_index": story_index,
                    "story_title": title,
                    "category": category,
                    "seed_label": seed_label,
                    "result_label": result.label,
                    "cosine": None if cosine is None else round(float(cosine), 6),
                    "final_score": round(float(result.final_score), 6),
                    "cluster_id": result.cluster_id,
                    "explanation": result.explanation,
                    "seed_text": seed_text,
                    "perturbed_text": perturbed_text,
                    "oracle_status": oracle_status,
                    "consistent": consistent,
                    "flipped": flipped,
                    "inherits_seed_label": None,  # legacy field; replaced by inherits_reference_label below
                }
            )
            if len(rows) % 50 == 0:
                print(f"progress: {len(rows)} cases scored", flush=True)

    # Oracle = verdict for the EXACT user submission of this story. An editorial
    # seed label is not the right reference: /v1/check receives an untrusted
    # tier-3 claim, which legitimately differs from a trusted seeded article.
    reference_by_story: dict[int, str | None] = {}
    for row in rows:
        if row["category"] == "exact":
            reference_by_story[row["story_index"]] = row["result_label"]
    for row in rows:
        reference = reference_by_story.get(row["story_index"])
        has_oracle = reference is not None and row["result_label"] is not None
        row["reference_label"] = reference
        if has_oracle:
            same = row["result_label"] == reference
            row["consistent"] = same
            row["flipped"] = not same
            if row["category"] == "number_date":
                row["inherits_reference_label"] = same
                row["oracle_status"] = "inherits_reference" if same else "changed_verdict"
            else:
                row["oracle_status"] = "consistent" if same else "flipped"
        else:
            row["consistent"] = False
            row["flipped"] = False
            row["oracle_status"] = "unlabeled"
            if row["category"] == "number_date":
                row["inherits_reference_label"] = None

    with JSONL_PATH.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    labeled = [r for r in rows if r["reference_label"] is not None]
    unlabeled = [r for r in rows if r["reference_label"] is None]
    consistent_rows = [r for r in labeled if r["consistent"]]
    flipped_rows = [r for r in labeled if r["flipped"]]
    total_oracle = len(labeled)

    per_category: dict[str, dict[str, int]] = {}
    for category in CATEGORIES:
        cat_rows = [r for r in rows if r["category"] == category]
        cat_labeled = [r for r in cat_rows if r["reference_label"] is not None]
        per_category[category] = {
            "total": len(cat_rows),
            "labeled": len(cat_labeled),
            "unlabeled": len(cat_rows) - len(cat_labeled),
            "consistent": sum(1 for r in cat_labeled if r["consistent"]),
            "flipped": sum(1 for r in cat_labeled if r["flipped"]),
        }

    nd_labeled = [r for r in rows if r["category"] == "number_date" and r["reference_label"] is not None]
    nd_inherits = sum(1 for r in nd_labeled if r["inherits_reference_label"])

    worst = sorted(
        rows,
        key=lambda r: (
            not (r["reference_label"] is not None and r["flipped"]),
            r["cosine"] if r["cosine"] is not None else 2.0,
        ),
    )[:10]

    lines: list[str] = []
    lines.append("# Consistency baseline — CURRENT product, no code changes")
    lines.append("")
    lines.append(
        "This is the **current NetSentry product baseline**. It was measured against the "
        "unmodified codebase: no application source was changed, nothing was trained, and "
        "no verdict thresholds were tuned. The numbers below are exactly what "
        "`scripts/eval_consistency.py` printed."
    )
    lines.append("")
    lines.append(
        "For each of the 50 `run.py::DEMO_STORIES`, the seed text is `title + content` "
        "(the `text` a `/v1/check` caller would submit). Each case builds a `NewsItem` "
        "the same way `api/routes/check.py` does for user submissions "
        "(`source_key=unverified_twitter`, credibility `0.30`, tier `3`, "
        "`language=\"en\"`, `label=None`) and calls `pipeline.process_item()`. "
        "Before every case, `pipeline._cluster_items` and `pipeline._cluster_centroids` "
        "are saved and cleared, and restored afterwards, so each verdict is computed "
        "from one fresh cluster. Cosine similarity uses the real cached "
        "`paraphrase-multilingual-MiniLM-L12-v2` model with `HF_HUB_OFFLINE=1`; it is "
        "evidence only, not a threshold."
    )
    lines.append("")
    lines.append(
        "Oracle: consistency means invariance to wording, NOT agreement with the "
        "editorial seed label. `/v1/check` receives an untrusted tier-3 user claim, so "
        "an exact copy can legitimately score differently from a trusted seeded "
        "article. The reference is therefore the verdict for the EXACT user submission "
        "of the same story. For `exact`, `synonym`, `typo`, `deletion` and `reorder`, "
        "the verdict must equal that reference. For `number_date`, inheritance of the "
        "reference verdict is recorded as a **risk signal**, not correctness. "
        "`seed_label` is retained in the JSONL as metadata only."
    )
    lines.append("")
    lines.append("## Totals")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Total cases written | {len(rows)} |")
    lines.append(f"| Cases with a usable label oracle | {total_oracle} |")
    lines.append(f"| Unlabeled cases (excluded from flip counts) | {len(unlabeled)} |")
    lines.append(f"| Consistent (verdict == exact-submission reference) | {len(consistent_rows)} |")
    lines.append(f"| Flipped (verdict != exact-submission reference) | {len(flipped_rows)} |")
    lines.append(f"| Flip rate (flipped / labeled cases) | {_fmt_pct(len(flipped_rows), total_oracle)} |")
    lines.append("")
    lines.append("## Per-category outcomes")
    lines.append("")
    lines.append("| Category | Total cases | Labeled | Consistent | Flipped | Flip rate |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for category in CATEGORIES:
        stat = per_category[category]
        lines.append(
            f"| {category} | {stat['total']} | {stat['labeled']} | {stat['consistent']} "
            f"| {stat['flipped']} | {_fmt_pct(stat['flipped'], stat['labeled'])} |"
        )
    lines.append("")
    lines.append(
        "For `number_date`, consistent means the verdict silently inherited the "
        "exact-submission reference; that is a risk signal, not a correctness result."
    )
    lines.append("")
    lines.append("## number_date inheritance")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Labeled number_date cases | {len(nd_labeled)} |")
    lines.append(f"| Inherited exact-submission reference (flip risk) | {nd_inherits} |")
    lines.append(f"| Changed verdict | {len(nd_labeled) - nd_inherits} |")
    lines.append("")
    skipped_text = ", ".join(f"{k}={skipped[k]}" for k in ("synonym", "typo", "deletion", "reorder"))
    lines.append(f"Perturbations skipped because no target was found: {skipped_text}.")
    lines.append("")
    lines.append("## Worst 10 cases (flipped first, then lowest cosine)")
    lines.append("")
    lines.append("| Case | Category | Reference (exact) | Result | Seed label (metadata) | Cosine | Score |")
    lines.append("| --- | --- | --- | --- | --- | ---: | ---: |")
    for row in worst:
        reference = row["reference_label"] if row["reference_label"] is not None else "null"
        seed_label = row["seed_label"] if row["seed_label"] is not None else "null"
        cosine = "n/a" if row["cosine"] is None else f"{row['cosine']:.6f}"
        lines.append(
            f"| {row['case_id']} | {row['category']} | {_md(reference)} "
            f"| {_md(row['result_label'])} | {_md(seed_label)} | {cosine} | {row['final_score']:.6f} |"
        )
    lines.append("")
    lines.append("Full per-case evidence (including explanations and both texts) is in "
                 "`data/heldout/consistency_baseline.jsonl`.")
    lines.append("")
    lines.append("Reproduce: `.venv311\\Scripts\\python.exe scripts\\eval_consistency.py`")
    lines.append("")

    DOC_PATH.write_text("\n".join(lines), encoding="utf-8")

    print(f"TOTAL_CASES={len(rows)} LABELED_ORACLE={total_oracle} UNLABELED={len(unlabeled)}")
    print(
        f"CONSISTENT={len(consistent_rows)} FLIPPED={len(flipped_rows)} "
        f"FLIP_RATE={_fmt_pct(len(flipped_rows), total_oracle)}"
    )
    for category in CATEGORIES:
        stat = per_category[category]
        print(
            f"CATEGORY {category} total={stat['total']} labeled={stat['labeled']} "
            f"consistent={stat['consistent']} flipped={stat['flipped']} "
            f"flip_rate={_fmt_pct(stat['flipped'], stat['labeled'])}"
        )
    print(
        f"NUMBER_DATE labeled={len(nd_labeled)} inherits_reference={nd_inherits} "
        f"changed_verdict={len(nd_labeled) - nd_inherits}"
    )
    print(f"SKIPPED {dict(skipped)}")
    for row in worst:
        print(
            f"WORST case={row['case_id']} category={row['category']} "
            f"reference={row['reference_label']} result={row['result_label']} "
            f"seed={row['seed_label']} cosine={row['cosine']} score={row['final_score']}"
        )
    print(f"WROTE {JSONL_PATH.relative_to(ROOT)}")
    print(f"WROTE {DOC_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(run())
