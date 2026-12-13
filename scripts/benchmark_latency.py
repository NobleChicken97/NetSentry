"""Measure warm /v1/check latency and throughput against a running API.

This is a monitoring script, not a load generator: it sends a small number of
sequential requests after a warmup, so the numbers describe interactive use on
the CPU demo rather than saturation behaviour.

Usage:
  python scripts/benchmark_latency.py --requests 20
  python scripts/benchmark_latency.py --base-url http://127.0.0.1:8013 --output data/processed/latency_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEXT = "A viral post claims the RBI has demonetised 2000 rupee notes."


def _percentiles(values: list[float]) -> dict:
    return {
        f"p{point}": float(np.percentile(values, point))
        for point in (50, 90, 95, 99)
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key", default="demo-key-2026")
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "processed" / "latency_report.json",
    )
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    headers = {"X-API-Key": args.api_key, "Content-Type": "application/json"}
    payload = {"text": args.text}

    try:
        with httpx.Client(timeout=args.timeout) as client:
            health_start = time.perf_counter()
            health = client.get(f"{base}/v1/health")
            health_ms = (time.perf_counter() - health_start) * 1000.0
            health.raise_for_status()
            for _ in range(args.warmup):
                client.post(f"{base}/v1/check", headers=headers, json=payload)

            latencies: list[float] = []
            statuses: dict[str, int] = {}
            started = time.perf_counter()
            for _ in range(args.requests):
                request_start = time.perf_counter()
                response = client.post(f"{base}/v1/check", headers=headers, json=payload)
                latencies.append((time.perf_counter() - request_start) * 1000.0)
                status = str(response.status_code)
                statuses[status] = statuses.get(status, 0) + 1
            elapsed = time.perf_counter() - started
    except Exception as exc:
        print(f"latency benchmark failed: {exc}", file=sys.stderr)
        return 1

    report = {
        "base_url": base,
        "requests": args.requests,
        "warmup": args.warmup,
        "health_ms": round(health_ms, 1),
        "status_counts": statuses,
        "latency_ms": {
            "mean": round(float(np.mean(latencies)), 1),
            "min": round(float(np.min(latencies)), 1),
            "max": round(float(np.max(latencies)), 1),
            **_percentiles(latencies),
        },
        "throughput_rps": round(args.requests / elapsed, 2) if elapsed else None,
        "note": "Sequential, warm requests against the CPU demo; not a saturation test.",
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
