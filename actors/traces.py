"""Behavioral trace extraction for coordination detection."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import Iterable
from urllib.parse import urlparse


def build_user_traces(events: Iterable[dict]) -> dict[str, dict]:
    """Build per-user behavioral traces.

    The first-pass trace format keeps frequency features that can later be
    vectorized for TF-IDF/cosine similarity.
    """
    traces: dict[str, dict] = {}
    for event in events:
        user_id = _string_id(event.get("user_id"))
        timestamp = event.get("timestamp")
        if user_id is None or not isinstance(timestamp, datetime):
            continue

        trace = traces.setdefault(user_id, _empty_trace(user_id))
        raw = event.get("raw") or {}
        entities = raw.get("entities") or {}

        trace["event_count"] += 1
        tweet_id = _string_id(event.get("tweet_id"))
        if tweet_id is not None:
            trace["tweet_ids"].append(tweet_id)

        _update_seen_bounds(trace, timestamp)
        trace["active_hours"][_active_hour(timestamp)] += 1

        for hashtag in _iter_dicts(entities.get("hashtags")):
            text = hashtag.get("text")
            if isinstance(text, str) and text:
                trace["hashtags"][text.lower()] += 1

        for url in _iter_dicts(entities.get("urls")):
            normalized_url = _extract_url(url)
            if normalized_url is None:
                continue
            trace["urls"][normalized_url] += 1
            domain = _extract_domain(normalized_url)
            if domain:
                trace["domains"][domain] += 1

        for mention in _iter_dicts(entities.get("user_mentions")):
            mentioned_user_id = _string_id(mention.get("id_str") or mention.get("id"))
            if mentioned_user_id is not None:
                trace["mentioned_users"][mentioned_user_id] += 1

        retweeted_id = _retweeted_tweet_id(raw)
        if retweeted_id is not None:
            trace["retweeted_tweet_ids"][retweeted_id] += 1

    return {user_id: _finalize_trace(trace) for user_id, trace in sorted(traces.items())}


def _empty_trace(user_id: str) -> dict:
    return {
        "user_id": user_id,
        "event_count": 0,
        "tweet_ids": [],
        "hashtags": Counter(),
        "urls": Counter(),
        "domains": Counter(),
        "mentioned_users": Counter(),
        "retweeted_tweet_ids": Counter(),
        "active_hours": Counter(),
        "first_seen": None,
        "last_seen": None,
    }


def _update_seen_bounds(trace: dict, timestamp: datetime) -> None:
    if trace["first_seen"] is None or timestamp < trace["first_seen"]:
        trace["first_seen"] = timestamp
    if trace["last_seen"] is None or timestamp > trace["last_seen"]:
        trace["last_seen"] = timestamp


def _active_hour(timestamp: datetime) -> str:
    if timestamp.tzinfo is None:
        return timestamp.strftime("%Y-%m-%dT%H")
    return timestamp.astimezone(timezone.utc).strftime("%Y-%m-%dT%H")


def _iter_dicts(value: object) -> list[dict]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _extract_url(url_entity: dict) -> str | None:
    value = url_entity.get("expanded_url") or url_entity.get("url")
    if not isinstance(value, str) or not value:
        return None
    return value


def _extract_domain(url: str) -> str | None:
    parsed = urlparse(url)
    if parsed.netloc:
        return parsed.netloc.lower()
    return None


def _retweeted_tweet_id(raw_tweet: dict) -> str | None:
    retweeted = raw_tweet.get("retweeted_status")
    if not isinstance(retweeted, dict):
        return None
    return _string_id(retweeted.get("id_str") or retweeted.get("id"))


def _string_id(value: object) -> str | None:
    if value is None:
        return None
    return str(value)


def _finalize_trace(trace: dict) -> dict:
    finalized = dict(trace)
    for key in (
        "hashtags",
        "urls",
        "domains",
        "mentioned_users",
        "retweeted_tweet_ids",
        "active_hours",
    ):
        finalized[key] = dict(sorted(trace[key].items()))
    return finalized
