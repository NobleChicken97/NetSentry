"""Live virality-risk predictor (research surface).

Wraps the logistic-on-handcrafted-features model (overall LOEO mean macro-F1
0.690 vs nearest-centroid 0.3935 -- see `scripts/train_virality_model.py`).

HONESTY CONTRACT (mirrors the veracity-side B-1 decision):
  * This predicts **virality class** (low/medium/high), NOT truthfulness.
    It must never be shown as a fake/real verdict.
  * Labels are **event-relative tertiles** (per-event reaction-count quantiles),
    so a "high" here means "high within its own event", not an absolute scale.
The production veracity detector is unchanged by this module.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from ml.data.baseline_dataset import build_baseline_examples
from ml.data.features import FEATURE_NAMES
from ml.eval.virality import VIRALITY_LABELS

LOGGER = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = _REPO_ROOT / "models/trained/virality_logistic.joblib"

DEFAULT_WINDOW_TYPE = "time"
DEFAULT_WINDOW_VALUE = 120

DISCLAIMER = (
    "Virality risk only -- not a truthfulness verdict. Classes are event-relative "
    "tertiles (low/medium/high within the cascade's own event)."
)

_MODEL_CACHE: dict[str, dict] = {}


def _window_key(window_type: str, window_value: int) -> str:
    return f"{window_type}|{int(window_value)}"


def normalize_cascade_events(raw_events: Iterable[dict]) -> list[dict]:
    """Normalize a public cascade (JSON) into the internal event shape.

    Public event fields: timestamp (ISO8601 str or datetime), user_id, tweet_id,
    kind ("source" | "reply"), text, in_reply_to_tweet_id (optional),
    mentions (list of user-id strings, optional), user (optional dict with
    followers_count/verified/screen_name/id).
    """
    normalized: list[dict] = []
    for index, raw in enumerate(raw_events):
        timestamp = raw.get("timestamp")
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        if timestamp is None:
            raise ValueError(f"Event {index} is missing a timestamp")
        if timestamp.tzinfo is not None:
            timestamp = timestamp.astimezone(timezone.utc).replace(tzinfo=None)

        user = raw.get("user") or {}
        user_id = str(raw.get("user_id") or user.get("id") or user.get("id_str") or "")
        if not user_id:
            raise ValueError(f"Event {index} is missing user_id")

        mentions = raw.get("mentions") or []
        mention_dicts = [
            {"id_str": str(m) if not isinstance(m, dict) else str(m.get("id_str") or m.get("id") or "")}
            for m in mentions
        ]

        normalized.append(
            {
                "timestamp": timestamp,
                "tweet_id": str(raw.get("tweet_id") or f"evt-{index}"),
                "user_id": user_id,
                "kind": raw.get("kind") or ("source" if index == 0 else "reply"),
                "text": raw.get("text") or "",
                "raw": {
                    "user": {
                        "id_str": user_id,
                        "screen_name": user.get("screen_name"),
                        "followers_count": user.get("followers_count"),
                        "friends_count": user.get("friends_count"),
                        "verified": user.get("verified"),
                    },
                    "in_reply_to_status_id_str": raw.get("in_reply_to_tweet_id"),
                    "entities": {"user_mentions": mention_dicts},
                },
            }
        )

    normalized.sort(key=lambda event: event["timestamp"])
    return normalized


def extract_cascade_features(
    events: list[dict],
    *,
    window_type: str = DEFAULT_WINDOW_TYPE,
    window_value: int = DEFAULT_WINDOW_VALUE,
) -> tuple[dict[str, float], list[float]]:
    """Truncate + featurize a single cascade.

    Uses the same builder as training to guarantee zero train/serve drift.
    """
    events = normalize_cascade_events(events) if events and not _is_internal(events[0]) else list(events)
    thread = {"events": events}
    examples = build_baseline_examples([thread], window_type=window_type, window_value=window_value)
    if not examples:
        raise ValueError("Cascade produced no examples (empty events)")
    example = examples[0]
    return example["features"], example["feature_vector"]


def _is_internal(event: dict) -> bool:
    return isinstance(event.get("timestamp"), datetime) and isinstance(event.get("raw"), dict)


def load_model(model_path: Path | str | None = None) -> dict:
    """Load (and cache) the trained virality artifact."""
    path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    cache_key = str(path)
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]
    if not path.exists():
        raise FileNotFoundError(
            f"Virality model not found: {path}. Train it with "
            f"`python scripts/train_virality_model.py`."
        )
    import joblib

    artifact = joblib.load(path)
    _MODEL_CACHE[cache_key] = artifact
    return artifact


def predict_virality(
    events: Iterable[dict],
    *,
    window_type: str = DEFAULT_WINDOW_TYPE,
    window_value: int = DEFAULT_WINDOW_VALUE,
    model_path: Path | str | None = None,
) -> dict:
    """Predict virality class for a single cascade.

    Returns a dict with window, class index/label, per-label probabilities,
    raw feature vector length and the honesty disclaimer.
    """
    artifact = load_model(model_path)
    models: dict[str, object] = artifact.get("models", {})
    key = _window_key(window_type, window_value)
    if key not in models:
        available = ", ".join(sorted(models)) or "(none)"
        raise ValueError(f"No virality model for window {key}. Available: {available}")

    events_list = list(events)
    if not events_list:
        raise ValueError("Cascade must contain at least one event")

    features, vector = extract_cascade_features(
        events_list, window_type=window_type, window_value=window_value
    )
    model = models[key]
    proba = model.predict_proba([vector])[0]
    class_index = int(max(range(len(proba)), key=lambda idx: proba[idx]))
    probabilities = {
        label: float(proba[idx]) for idx, label in enumerate(VIRALITY_LABELS)
    }
    return {
        "window_type": window_type,
        "window_value": int(window_value),
        "virality_class": class_index,
        "virality_label": VIRALITY_LABELS[class_index],
        "probabilities": probabilities,
        "cascade_size": int(features.get("cascade_size", 0)),
        "feature_names": list(artifact.get("feature_names", FEATURE_NAMES)),
        "model": artifact.get("model_name", "logistic"),
        "disclaimer": DISCLAIMER,
    }


def model_info(model_path: Path | str | None = None) -> dict:
    """Return non-secret metadata about the loaded artifact."""
    artifact = load_model(model_path)
    return {
        "model_name": artifact.get("model_name", "logistic"),
        "feature_names": list(artifact.get("feature_names", FEATURE_NAMES)),
        "windows": list(artifact.get("windows", [])),
        "created_utc": artifact.get("created_utc"),
        "training": artifact.get("training", {}),
    }


def load_benchmark(benchmark_path: Path | str | None = None) -> dict:
    """Load the committed LOEO benchmark JSON for the research panel."""
    path = Path(benchmark_path) if benchmark_path else _REPO_ROOT / "data/processed/virality_benchmark.json"
    if not path.exists():
        return {"available": False, "path": str(path)}
    data = json.loads(path.read_text(encoding="utf-8"))
    data["available"] = True
    return data
