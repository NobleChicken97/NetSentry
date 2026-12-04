from __future__ import annotations

from datetime import datetime, timezone

import pytest

from actors.traces import build_user_traces
from ml.eval.loeo import build_loeo_splits


def test_build_loeo_splits_holds_out_each_event() -> None:
    threads = [
        {"thread_id": "c1", "event": "charliehebdo", "label": "rumour"},
        {"thread_id": "c2", "event": "charliehebdo", "label": "non-rumour"},
        {"thread_id": "f1", "event": "ferguson", "label": "rumour"},
        {"thread_id": "s1", "event": "sydneysiege", "label": "non-rumour"},
    ]

    splits = build_loeo_splits(threads)

    assert [split["held_out_event"] for split in splits] == ["charliehebdo", "ferguson", "sydneysiege"]
    charlie_split = splits[0]
    assert charlie_split["test_ids"] == ["c1", "c2"]
    assert charlie_split["train_ids"] == ["f1", "s1"]


def test_build_loeo_splits_rejects_missing_event() -> None:
    with pytest.raises(ValueError):
        build_loeo_splits([{"thread_id": "missing-event"}])


def test_build_user_traces_extracts_coordination_features() -> None:
    events = [
        {
            "tweet_id": "t1",
            "user_id": "u1",
            "timestamp": datetime(2026, 1, 1, 10, 5, tzinfo=timezone.utc),
            "raw": {
                "entities": {
                    "hashtags": [{"text": "News"}],
                    "urls": [{"expanded_url": "https://example.com/a"}],
                    "user_mentions": [{"id_str": "u2"}],
                },
                "retweeted_status": {"id_str": "rt1"},
            },
        },
        {
            "tweet_id": "t2",
            "user_id": "u1",
            "timestamp": datetime(2026, 1, 1, 10, 30, tzinfo=timezone.utc),
            "raw": {
                "entities": {
                    "hashtags": [{"text": "news"}],
                    "urls": [{"url": "https://example.com/b"}],
                    "user_mentions": [{"id": 3}],
                }
            },
        },
    ]

    traces = build_user_traces(events)

    assert traces["u1"]["event_count"] == 2
    assert traces["u1"]["hashtags"] == {"news": 2}
    assert traces["u1"]["domains"] == {"example.com": 2}
