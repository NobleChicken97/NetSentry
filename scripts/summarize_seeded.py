"""Summarize seeded-mode consistency results. Measurement only."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]] or [
        ROOT / "data" / "heldout" / "consistency_seeded_a.jsonl",
        ROOT / "data" / "heldout" / "consistency_seeded_b.jsonl",
    ]
    rows: list[dict] = []
    for path in paths:
        if not path.exists():
            print(f"MISSING {path.name}")
            continue
        rows.extend(json.loads(line) for line in path.open(encoding="utf-8") if line.strip())

    total = len(rows)
    flipped = [r for r in rows if not r["consistent"]]
    print(f"TOTAL={total} CONSISTENT={total - len(flipped)} FLIPPED={len(flipped)} "
          f"FLIP_RATE={(len(flipped) / total if total else 0):.4%}")
    for category in ("exact", "synonym", "typo", "deletion", "reorder", "number_date"):
        subset = [r for r in rows if r["category"] == category]
        bad = sum(1 for r in subset if not r["consistent"])
        print(f"CATEGORY {category} total={len(subset)} flipped={bad} "
              f"rate={(bad / len(subset) if subset else 0):.4%}")
    print("TRANSITIONS", Counter((r["seed_verdict"], r["result_verdict"]) for r in flipped))
    print("SAME_CLUSTER", Counter((r["same_cluster"], r["consistent"]) for r in rows))
    print("BY_STORY", Counter(r["story_index"] for r in flipped))
    for r in flipped[:40]:
        print(f"FLIP {r['case_id']} {r['seed_verdict']}->{r['result_verdict']} "
              f"cos={r['cosine']} seed_score={r['seed_score']} "
              f"result_score={r['result_score']} same_cluster={r['same_cluster']}")


if __name__ == "__main__":
    main()
