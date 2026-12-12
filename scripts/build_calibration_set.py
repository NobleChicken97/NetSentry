"""Build a labeled calibration set by running the 50 demo stories through the pipeline.

The output is JSONL with the model inputs (final + four component scores), the
predicted label, and the expected label derived from the demo story's label.
It is the bridge between the shipped pipeline and the calibration/conformal
evaluation in ``models/calibration.py``.

Usage:
  python scripts/build_calibration_set.py
  python scripts/build_calibration_set.py --limit 20 --output data/processed/calib_small.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import process_item
from run import DEMO_STORIES
from sources.fetcher import NewsItem

_EXPECTED = {"fake": "FAKE", "real": "REAL", None: "UNVERIFIED"}


def _item(story: dict) -> NewsItem:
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


async def build(output: Path, limit: int | None) -> dict:
    stories = DEMO_STORIES[:limit] if limit else DEMO_STORIES
    rows: list[dict] = []
    for story in stories:
        item = _item(story)
        try:
            result = await process_item(item)
        except Exception as exc:
            print(f"skip {story['title'][:60]!r}: {exc}")
            continue
        rows.append(
            {
                "claim_id": item.id,
                "headline": item.title,
                "language": item.language,
                "expected_label": _EXPECTED.get(story.get("label"), "UNVERIFIED"),
                "predicted_label": result.label,
                "predicted_confidence": result.confidence,
                "final_score": result.final_score,
                "content_score": result.content_score,
                "temporal_score": result.temporal_score,
                "source_score": result.source_score,
                "cross_source_score": result.cross_source_score,
                "rag_confidence": result.rag_confidence,
                "coverage": result.rag_language_coverage,
            }
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    return {
        "n": len(rows),
        "expected": dict(Counter(row["expected_label"] for row in rows)),
        "predicted": dict(Counter(row["predicted_label"] for row in rows)),
        "output": str(output),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "processed" / "calibration_set.jsonl",
    )
    parser.add_argument("--limit", type=int, default=None, help="Use only the first N demo stories")
    args = parser.parse_args()
    summary = asyncio.run(build(args.output, args.limit))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
