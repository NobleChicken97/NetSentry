from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone

from ml.data.loader import load_pheme_rnr
from ml.data.truncate import truncate_by_count, truncate_by_time
from graph.builder import build_temporal_graph


def _tweet(
    tweet_id: str,
    user_id: str,
    created_at: str,
    text: str,
    *,
    in_reply_to_status_id: str | None = None,
    mentions: list[dict] | None = None,
) -> dict:
    return {
        "id_str": tweet_id,
        "text": text,
        "created_at": created_at,
        "in_reply_to_status_id_str": in_reply_to_status_id,
        "user": {
            "id_str": user_id,
            "screen_name": f"user_{user_id}",
            "followers_count": 10,
            "friends_count": 5,
            "verified": False,
        },
        "entities": {"user_mentions": mentions or []},
    }


def _write_json(path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _write_sample_pheme(root_dir):
    pheme_root = root_dir / "pheme-rnr-dataset"
    thread_dir = pheme_root / "charliehebdo" / "rumours" / "thread-1"

    _write_json(
        thread_dir / "source-tweet" / "source-1.json",
        _tweet("source-1", "user-source", "Wed Jan 07 12:00:00 +0000 2015", "source"),
    )
    _write_json(
        thread_dir / "reactions" / "reply-1.json",
        _tweet(
            "reply-1",
            "user-reply-1",
            "Wed Jan 07 12:10:00 +0000 2015",
            "reply one",
            in_reply_to_status_id="source-1",
            mentions=[{"id_str": "user-source", "screen_name": "user_user-source"}],
        ),
    )
    _write_json(
        thread_dir / "reactions" / "reply-2.json",
        _tweet(
            "reply-2",
            "user-reply-2",
            "Wed Jan 07 13:00:00 +0000 2015",
            "reply two",
            in_reply_to_status_id="reply-1",
            mentions=[{"id_str": "user-reply-1", "screen_name": "user_user-reply-1"}],
        ),
    )
    return pheme_root


def test_loader_resolves_nested_pheme_root_and_sorts_events(tmp_path) -> None:
    _write_sample_pheme(tmp_path)
    threads = load_pheme_rnr(tmp_path)

    assert len(threads) == 1
    thread = threads[0]
    assert thread["thread_id"] == "thread-1"
    assert thread["event"] == "charliehebdo"
    assert thread["stats"]["reaction_count"] == 2


def test_early_window_truncation_by_time_and_count() -> None:
    events = [
        {"timestamp": datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)},
        {"timestamp": datetime(2026, 1, 1, 12, 10, tzinfo=timezone.utc)},
        {"timestamp": datetime(2026, 1, 1, 13, 0, tzinfo=timezone.utc)},
    ]

    assert len(truncate_by_time(events, minutes=30)) == 2
    assert len(truncate_by_time(events, minutes=60)) == 3
    assert truncate_by_count(events, count=2) == events[:2]


def test_graph_builder_creates_temporal_graph_shape(tmp_path) -> None:
    _write_sample_pheme(tmp_path)
    thread = load_pheme_rnr(tmp_path)[0]

    graph = build_temporal_graph(thread)
    edge_counts = Counter(edge["edge_type"] for edge in graph["edges"])

    assert graph["thread_id"] == "thread-1"
    assert graph["cascade_size"] == 3
    assert graph["depth"] == 2
    assert edge_counts["authored"] == 3
