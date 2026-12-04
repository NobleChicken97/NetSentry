"""Early-window truncation utilities."""
from __future__ import annotations

from datetime import timedelta
from typing import Iterable


def truncate_by_time(events: Iterable[dict], minutes: int) -> list[dict]:
    """Return events within the first N minutes from the first event."""
    events_list = list(events)
    if not events_list:
        return []
    start = events_list[0]["timestamp"]
    cutoff = start + timedelta(minutes=minutes)
    return [event for event in events_list if event["timestamp"] <= cutoff]


def truncate_by_count(events: Iterable[dict], count: int) -> list[dict]:
    """Return the first N events in timestamp order."""
    events_list = list(events)
    return events_list[:count]
