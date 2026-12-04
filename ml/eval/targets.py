"""Target computation utilities."""
from __future__ import annotations

from datetime import datetime
from typing import Iterable


def compute_time_to_peak_hours(
    events: Iterable[dict],
    *,
    bin_hours: int = 1,
) -> float:
    """Compute time-to-peak based on the busiest activity bin.

    Returns the number of hours from the first event to the start of the
    busiest bin. Uses 1-hour bins by default.
    """
    events_list = [event for event in events if isinstance(event.get("timestamp"), datetime)]
    if not events_list:
        return 0.0

    events_list.sort(key=lambda event: event["timestamp"])
    start = events_list[0]["timestamp"]
    bin_seconds = float(bin_hours) * 3600.0

    counts: dict[int, int] = {}
    for event in events_list:
        delta = (event["timestamp"] - start).total_seconds()
        bin_index = int(delta // bin_seconds)
        counts[bin_index] = counts.get(bin_index, 0) + 1

    peak_bin = min(
        (bin_index for bin_index, count in counts.items() if count == max(counts.values())),
        default=0,
    )
    return float(peak_bin * bin_hours)
