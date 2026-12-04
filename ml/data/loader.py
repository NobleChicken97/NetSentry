"""Dataset loaders.

Phase 0 focuses on the PHEME 5-event figshare release.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

RUMOUR_DIR_NAMES = {"rumours", "rumors", "rumour", "rumor"}
NON_RUMOUR_DIR_NAMES = {
    "non-rumours",
    "non-rumors",
    "nonrumours",
    "nonrumors",
    "non-rumour",
    "non-rumor",
}
PHEME_EVENT_DIR_NAMES = {
    "charliehebdo",
    "ferguson",
    "germanwings-crash",
    "ottawashooting",
    "sydneysiege",
}
PHEME_DATASET_DIR_NAMES = {
    "pheme-rnr-dataset",
    "phemernrdataset",
    "pheme_rnr_dataset",
}


def load_pheme_rnr(root_dir: Path) -> list[dict]:
    """Load PHEME rumours/non-rumours threads.

    Returns a list of normalized thread dictionaries with:
    - thread_id, event, label, veracity
    - source (event dict), reactions (list), events (source + reactions)
    - annotation, structure, stats
    """
    root_dir = _resolve_pheme_root(root_dir)

    threads: list[dict] = []
    skipped: list[str] = []

    for event_dir in _iter_event_dirs(root_dir):
        for label_dir, label in _iter_label_dirs(event_dir):
            for thread_dir in sorted(label_dir.iterdir()):
                if not thread_dir.is_dir():
                    continue
                thread = _load_thread(thread_dir, event_dir.name, label)
                if thread is None:
                    skipped.append(str(thread_dir))
                    continue
                threads.append(thread)

    _log_summary(threads, skipped)
    return threads


def _resolve_pheme_root(root_dir: Path) -> Path:
    root_dir = root_dir.expanduser().resolve()
    if not root_dir.exists():
        raise FileNotFoundError(f"PHEME root_dir not found: {root_dir}")

    if _has_event_dirs(root_dir):
        return root_dir

    candidates = [
        path
        for path in root_dir.iterdir()
        if path.is_dir() and path.name.lower() in PHEME_DATASET_DIR_NAMES
    ]
    if not candidates:
        candidates = [
            path
            for path in root_dir.iterdir()
            if path.is_dir() and "pheme" in path.name.lower() and "dataset" in path.name.lower()
        ]

    for candidate in sorted(candidates):
        if _has_event_dirs(candidate):
            LOGGER.info("Resolved PHEME root_dir %s to %s", root_dir, candidate)
            return candidate

    return root_dir


def _has_event_dirs(root_dir: Path) -> bool:
    child_names = {path.name.lower() for path in root_dir.iterdir() if path.is_dir()}
    return bool(child_names & PHEME_EVENT_DIR_NAMES)


def _iter_event_dirs(root_dir: Path) -> list[Path]:
    return sorted([path for path in root_dir.iterdir() if path.is_dir()])


def _iter_label_dirs(event_dir: Path) -> list[tuple[Path, str]]:
    label_dirs: list[tuple[Path, str]] = []
    for child in sorted(event_dir.iterdir()):
        if not child.is_dir():
            continue
        name = child.name.lower()
        if name in RUMOUR_DIR_NAMES or ("rumour" in name and "non" not in name):
            label_dirs.append((child, "rumour"))
        elif name in NON_RUMOUR_DIR_NAMES or ("non" in name and "rumour" in name):
            label_dirs.append((child, "non-rumour"))
    return label_dirs


def _load_thread(thread_dir: Path, event_name: str, label: str) -> dict | None:
    annotation = _read_json(thread_dir / "annotation.json")
    structure = _read_json(thread_dir / "structure.json")

    source_path = _find_source_tweet_path(thread_dir)
    if source_path is None:
        LOGGER.warning("Missing source tweet in %s", thread_dir)
        return None
    source_tweet = _read_json(source_path)
    if source_tweet is None:
        LOGGER.warning("Unreadable source tweet in %s", source_path)
        return None

    source_event = _tweet_to_event(source_tweet, kind="source")
    if source_event["timestamp"] is None:
        LOGGER.warning("Source tweet missing timestamp in %s", source_path)
        return None

    reactions = _load_reactions(thread_dir)
    events = [source_event] + reactions
    events = [event for event in events if event["timestamp"] is not None]
    events.sort(key=lambda event: event["timestamp"])

    veracity = _extract_veracity(annotation)
    stats = {
        "reaction_count": len(reactions),
        "event_count": len(events),
        "start_time": events[0]["timestamp"],
        "end_time": events[-1]["timestamp"],
    }

    return {
        "thread_id": thread_dir.name,
        "event": event_name,
        "label": label,
        "veracity": veracity,
        "source": source_event,
        "reactions": reactions,
        "events": events,
        "annotation": annotation,
        "structure": structure,
        "stats": stats,
    }


def _find_source_tweet_path(thread_dir: Path) -> Path | None:
    for child in sorted(thread_dir.iterdir()):
        if child.is_dir() and "source" in child.name.lower():
            json_files = sorted(child.glob("*.json"))
            if json_files:
                return json_files[0]
    for json_file in sorted(thread_dir.glob("*.json")):
        if "source" in json_file.name.lower():
            return json_file
    return None


def _load_reactions(thread_dir: Path) -> list[dict]:
    reactions: list[dict] = []
    for child in sorted(thread_dir.iterdir()):
        if child.is_dir() and "reaction" in child.name.lower():
            for json_path in sorted(child.glob("*.json")):
                tweet = _read_json(json_path)
                if tweet is None:
                    LOGGER.warning("Unreadable reaction tweet in %s", json_path)
                    continue
                event = _tweet_to_event(tweet, kind="reaction")
                if event["timestamp"] is None:
                    continue
                reactions.append(event)
            break
    reactions.sort(key=lambda event: event["timestamp"])
    return reactions


def _tweet_to_event(tweet: dict, kind: str) -> dict:
    timestamp = _parse_tweet_timestamp(tweet)
    user = tweet.get("user") or {}
    user_id = user.get("id_str") or _stringify_id(user.get("id"))
    tweet_id = tweet.get("id_str") or _stringify_id(tweet.get("id"))
    text = tweet.get("full_text") or tweet.get("text")
    return {
        "tweet_id": tweet_id,
        "user_id": user_id,
        "timestamp": timestamp,
        "text": text,
        "kind": kind,
        "raw": tweet,
    }


def _parse_tweet_timestamp(tweet: dict) -> datetime | None:
    created_at = tweet.get("created_at")
    if isinstance(created_at, str):
        try:
            return datetime.strptime(created_at, "%a %b %d %H:%M:%S %z %Y")
        except ValueError:
            return None
    timestamp_ms = tweet.get("timestamp_ms")
    if timestamp_ms is not None:
        try:
            return datetime.fromtimestamp(int(timestamp_ms) / 1000, tz=timezone.utc)
        except (ValueError, OSError):
            return None
    timestamp = tweet.get("timestamp")
    if timestamp is not None:
        try:
            return datetime.fromtimestamp(_parse_timestamp_value(timestamp), tz=timezone.utc)
        except (ValueError, OSError):
            return None
    return None


def _parse_timestamp_value(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value.isdigit():
        return float(value)
    raise ValueError("Unrecognized timestamp value")


def _stringify_id(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _extract_veracity(annotation: dict | None) -> str | None:
    if not annotation:
        return None
    for key in ("veracity", "label", "truth", "misinformation"):
        if key in annotation:
            return str(annotation[key])
    return None


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.warning("Failed to read JSON %s: %s", path, exc)
        return None


def _log_summary(threads: list[dict], skipped: list[str]) -> None:
    if not threads:
        LOGGER.warning("No PHEME threads loaded")
        return

    by_event: dict[str, int] = {}
    by_label: dict[str, int] = {}
    total_events = 0

    for thread in threads:
        by_event[thread["event"]] = by_event.get(thread["event"], 0) + 1
        by_label[thread["label"]] = by_label.get(thread["label"], 0) + 1
        total_events += len(thread.get("events", []))

    LOGGER.info("Loaded %d threads (%d events)", len(threads), total_events)
    LOGGER.info("Threads by event: %s", by_event)
    LOGGER.info("Threads by label: %s", by_label)
    if skipped:
        LOGGER.warning("Skipped %d threads with missing data", len(skipped))
