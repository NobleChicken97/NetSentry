"""Leave-one-event-out split utilities."""
from __future__ import annotations

from typing import Any, Iterable


def build_loeo_splits(items: Iterable[dict]) -> list[dict]:
    """Build LOEO train/test splits.

    Each split holds out one PHEME event and trains on all remaining events.
    Input items are usually normalized thread dictionaries from the loader.
    """
    items_list = list(items)
    _validate_events(items_list)

    event_names = sorted({str(item["event"]) for item in items_list})
    splits: list[dict] = []
    for event_name in event_names:
        train = [item for item in items_list if str(item["event"]) != event_name]
        test = [item for item in items_list if str(item["event"]) == event_name]
        splits.append(
            {
                "held_out_event": event_name,
                "train": train,
                "test": test,
                "train_ids": [_item_id(item, index) for index, item in enumerate(train)],
                "test_ids": [_item_id(item, index) for index, item in enumerate(test)],
                "train_count": len(train),
                "test_count": len(test),
                "train_events": sorted({str(item["event"]) for item in train}),
                "test_events": sorted({str(item["event"]) for item in test}),
            }
        )
    return splits


def _validate_events(items: list[dict]) -> None:
    for index, item in enumerate(items):
        if not item.get("event"):
            raise ValueError(f"LOEO item at index {index} is missing an event")


def _item_id(item: dict[str, Any], fallback_index: int) -> str:
    value = item.get("thread_id") or item.get("tweet_id") or item.get("id")
    if value is None:
        return str(fallback_index)
    return str(value)
