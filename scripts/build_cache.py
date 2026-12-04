"""Build dataset cache from raw PHEME data."""
from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

from _bootstrap import bootstrap_src

bootstrap_src()

from ml.data.loader import load_pheme_rnr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-dir", type=Path, default=Path("data/pheme"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/pheme_cache.pkl"),
        help="Path for the serialized thread cache.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load and summarize the dataset without writing a cache artifact.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")
    args = parse_args()
    threads = load_pheme_rnr(args.root_dir)
    events = sum(len(thread["events"]) for thread in threads)

    if args.dry_run:
        print(f"Loaded dry run: {len(threads)} threads, {events} events")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as cache_file:
        pickle.dump(threads, cache_file, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Wrote cache: {args.output} ({len(threads)} threads, {events} events)")


if __name__ == "__main__":
    main()
