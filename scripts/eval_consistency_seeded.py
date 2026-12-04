"""Seeded-mode wording consistency harness.

Unlike scripts/eval_consistency.py (cold-start, clusters cleared before every
case), this mirrors the user's reported evaluation scenario: each demo story is
pre-seeded through pipeline.process_item(), then exact/typo/deletion/reorder/
number_date deviations are submitted through the same /v1/check path WITHOUT
clearing the seed cluster. Consistency is measured against the verdict of the
seeded story, not the editorial label.

Measurement only: no application source changes, no training.
"""

from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"

import argparse
import asyncio
import copy
import hashlib
import importlib.util
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pipeline
from nlp.multilingual_embedder import cosine_similarity, embed_single
from run import DEMO_STORIES
from sources.fetcher import NewsItem

spec = importlib.util.spec_from_file_location("ec", ROOT / "scripts" / "eval_consistency.py")
ec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ec)

logging.getLogger().setLevel(logging.WARNING)


def _user_item(text: str) -> NewsItem:
    return NewsItem(
        id=hashlib.sha256(f"check:{text}".encode()).hexdigest()[:16],
        title=text[:200],
        content=text,
        url="",
        source_key="unverified_twitter",
        source_name="User submission",
        source_credibility=0.30,
        source_tier=3,
        published_at=datetime.now(timezone.utc),
        language="en",
    )


def _seed_item(story: dict) -> NewsItem:
    item_id = hashlib.sha256(f"demo:{story['title']}".encode()).hexdigest()[:16]
    return NewsItem(
        id=item_id,
        title=story["title"],
        content=story["content"],
        url=f"https://demo.example.com/{item_id}",
        source_key=story["source_key"],
        source_name=story["source_name"],
        source_credibility=story["source_credibility"],
        source_tier=story["source_tier"],
        published_at=datetime.now(timezone.utc),
        language=story["language"],
        label=story.get("label"),
    )


async def run(start: int, end: int, out: Path) -> None:
    rows: list[dict] = []
    for idx in range(start, end):
        story = DEMO_STORIES[idx]
        title, content = story["title"], story["content"]
        seed_text = f"{title} {content}"
        saved_items = copy.deepcopy(pipeline._cluster_items)
        saved_centroids = copy.deepcopy(pipeline._cluster_centroids)
        try:
            pipeline._cluster_items.clear()
            pipeline._cluster_centroids.clear()
            seed_result = await pipeline.process_item(_seed_item(story))
            variants: list[tuple[str, str, str]] = [("exact", title, content)]
            for category, fn in (
                ("synonym", ec._synonym),
                ("typo", ec._typo),
                ("deletion", ec._deletion),
                ("reorder", ec._reorder),
            ):
                variant = fn(title, content)
                if variant is not None:
                    variants.append((category, variant[0], variant[1]))
            for category, vtitle, vcontent in variants:
                perturbed = (
                    ec._number_date(seed_text)
                    if category == "number_date"
                    else f"{vtitle} {vcontent}"
                )
                result = await pipeline.process_item(_user_item(perturbed))
                sv = await embed_single(seed_text)
                pv = await embed_single(perturbed)
                cosine = (
                    round(float(cosine_similarity(sv, pv)), 6)
                    if sv is not None and pv is not None
                    else None
                )
                consistent = result.label == seed_result.label
                rows.append({
                    "case_id": f"{idx:02d}-{category}",
                    "story_index": idx,
                    "category": category,
                    "editorial_label": story.get("label"),
                    "seed_verdict": seed_result.label,
                    "seed_score": round(float(seed_result.final_score), 6),
                    "result_verdict": result.label,
                    "result_score": round(float(result.final_score), 6),
                    "cosine": cosine,
                    "same_cluster": result.cluster_id == seed_result.cluster_id,
                    "consistent": consistent,
                    "explanation": result.explanation,
                    "perturbed_text": perturbed,
                })
            print(f"story {idx} seed={seed_result.label} cases={len(variants)}", flush=True)
        finally:
            pipeline._cluster_items.clear()
            pipeline._cluster_items.update(saved_items)
            pipeline._cluster_centroids.clear()
            pipeline._cluster_centroids.update(saved_centroids)

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    flipped = sum(1 for r in rows if not r["consistent"])
    print(f"WROTE {out} rows={len(rows)} consistent={len(rows)-flipped} flipped={flipped}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=len(DEMO_STORIES))
    parser.add_argument("--out", default=str(ROOT / "data" / "heldout" / "consistency_seeded.jsonl"))
    args = parser.parse_args()
    asyncio.run(run(args.start, args.end, Path(args.out)))


if __name__ == "__main__":
    main()
