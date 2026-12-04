"""E2 coordination sanity: run detect_coordination on real PHEME user traces.

Reads data/processed/pheme_cache.pkl threads, converts tweet events to trace
events (user_id, timestamp, hashtags, mentions), runs both clustering methods,
and writes a summary to data/processed/e2_coord_sanity.json.

Usage: .venv311/Scripts/python.exe scripts/e2_coord_sanity.py
"""
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from actors.cluster import detect_coordination
from actors.traces import build_user_traces


def _trace_event(event: dict) -> dict | None:
    user_id = event.get("user_id")
    timestamp = event.get("timestamp")
    if not user_id or timestamp is None:
        return None
    # Pass through `raw` intact: build_user_traces reads entities ONLY from
    # event["raw"]["entities"]. (Earlier revision extracted hashtags/mentions
    # to top-level keys that build_user_traces ignores, silently emptying
    # every feature except hour-buckets. Verified 2026-10-16: cache raw HAS
    # entities.)
    raw = event.get("raw") or {}
    return {
        "user_id": str(user_id),
        "timestamp": timestamp,
        "tweet_id": event.get("tweet_id"),
        "raw": raw,
    }


def main() -> int:
    with open(ROOT / "data/processed/pheme_cache.pkl", "rb") as fh:
        threads = pickle.load(fh)
    if isinstance(threads, dict):
        threads = list(threads.values())

    events = []
    for thread in threads or []:
        for event in (thread or {}).get("events") or []:
            te = _trace_event(event)
            if te is not None:
                events.append(te)

    traces = build_user_traces(events)
    # Fail fast if features are empty (regression guard for the raw-drop bug).
    feat_total = sum(
        len(t.get("hashtags", {}))
        + len(t.get("mentioned_users", {}))
        + len(t.get("urls", {}))
        for t in traces.values()
    )
    print(f"traces={len(traces)} events={len(events)} entity_features={feat_total}", flush=True)
    assert feat_total > 0, "coordination features empty: check raw.entities passthrough"
    # Single-tweet users cannot show sustained coordination; filtering them
    # cuts the O(N^2) pair sweep (49k users, ~2.09 events/user) before scoring.
    active = {u: t for u, t in traces.items() if t.get("event_count", 0) >= 2}
    print(f"active_users(min_events>=2)={len(active)}", flush=True)
    traces = active
    out = {
        "threads": len(threads),
        "tweet_events": len(events),
        "users": len(traces),
        "methods": {},
    }
    for method in ("components", "louvain"):
        print(f"scoring method={method} ...", flush=True)
        clusters = detect_coordination(traces, min_similarity=0.5, max_edges=50000, method=method)
        print(f"scored method={method} clusters={len(clusters)}", flush=True)
        out["methods"][method] = {
            "clusters": len(clusters),
            "top": [
                {
                    "size": c["size"],
                    "avg_similarity": round(c["avg_similarity"], 4),
                    "suspicion_score": round(c["suspicion_score"], 4),
                    "edge_count": c["edge_count"],
                }
                for c in clusters[:5]
            ],
        }
    out_path = ROOT / "data/processed/e2_coord_sanity.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out["methods"], indent=1), flush=True)
    print(f"users={len(traces)} events={len(events)} -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
