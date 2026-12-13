"""Build a retrieval probe from the consistency baseline + the 50 demo stories.

Each row of ``data/heldout/consistency_baseline.jsonl`` is a perturbed claim
(typo, shouting, paraphrase, negation) tied to a demo story by ``story_index``.
The probe uses the 50 demo stories as the candidate corpus and each perturbed
claim as a query, so recall@k measures whether an encoder retrieves the right
story under realistic wording changes.

Usage:
  python scripts/build_retrieval_probe.py
  python scripts/build_retrieval_probe.py --output data/processed/retrieval_probe.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run import DEMO_STORIES

DEFAULT_BASELINE = ROOT / "data" / "heldout" / "consistency_baseline.jsonl"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "retrieval_probe.json"


def build(baseline_path: Path) -> dict:
    rows = [
        json.loads(line)
        for line in baseline_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    corpus = [
        {
            "id": f"story-{index}",
            "text": f"{story['title']}\n{story['content']}",
            "language": story["language"],
        }
        for index, story in enumerate(DEMO_STORIES)
    ]
    queries: list[dict] = []
    for row in rows:
        index = row.get("story_index")
        if not isinstance(index, int) or not 0 <= index < len(DEMO_STORIES):
            continue
        query = (row.get("perturbed_text") or "").strip()
        if not query:
            continue
        queries.append(
            {
                "query_id": row.get("case_id"),
                "query": query,
                "gold_id": f"story-{index}",
                "language": DEMO_STORIES[index]["language"],
                "category": row.get("category"),
                "consistent": row.get("consistent"),
            }
        )
    return {"corpus": corpus, "queries": queries}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    probe = build(args.baseline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(probe, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "queries": len(probe["queries"]),
                "candidates": len(probe["corpus"]),
                "languages": dict(Counter(q["language"] for q in probe["queries"])),
                "categories": dict(Counter(q["category"] for q in probe["queries"])),
                "output": str(args.output),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
