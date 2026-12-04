"""Extract PHEME source-tweet texts as weak-supervision content rows.

Reads data/processed/pheme_cache.pkl (5,802 threads from ml.data.loader),
maps rumour -> fake / non-rumour -> real, writes CSV with text,label columns
compatible with models/train_classifier.py.

Usage: python scripts/extract_pheme_content.py [--output data/datasets/pheme_content.csv]
"""
import argparse
import csv
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LABEL_MAP = {"rumour": "fake", "rumor": "fake", "non-rumour": "real", "non-rumor": "real"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/datasets/pheme_content.csv")
    parser.add_argument("--cache", default="data/processed/pheme_cache.pkl")
    args = parser.parse_args()

    cache_path = ROOT / args.cache
    out_path = ROOT / args.output
    with cache_path.open("rb") as fh:
        threads = pickle.load(fh)
    if isinstance(threads, dict):
        threads = list(threads.values())

    rows = 0
    skipped = 0
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["text", "label", "language", "source_dataset"])
        writer.writeheader()
        for thread in threads:
            source = (thread or {}).get("source") or {}
            text = (source.get("text") or "").strip().replace("\n", " ")
            label = LABEL_MAP.get(str((thread or {}).get("label", "")).strip().lower())
            if not text or label is None:
                skipped += 1
                continue
            lang = source.get("lang") or (thread or {}).get("language") or "und"
            writer.writerow({
                "text": text,
                "label": label,
                "language": lang,
                "source_dataset": f"pheme_{((thread or {}).get('event') or 'unknown')}",
            })
            rows += 1
    print(f"wrote {rows} rows, skipped {skipped} -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
