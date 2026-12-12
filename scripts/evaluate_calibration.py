"""Evaluate calibration, conformal, and selective-prediction metrics.

Input is JSONL, one object per line:
  {"label": "FAKE", "probs": [0.82, 0.10, 0.08]}

Usage:
  python scripts/evaluate_calibration.py --input calib.jsonl --alpha 0.10
  python scripts/evaluate_calibration.py --demo --output calib_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.calibration import evaluate


def _load(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if "label" not in row or "probs" not in row:
            raise SystemExit(f"{path}:{line_number}: expected 'label' and 'probs' keys")
        rows.append(row)
    if not rows:
        raise SystemExit(f"{path}: no rows")
    return rows


def _demo_rows() -> list[dict]:
    """Deterministic, clearly synthetic rows for a runnable smoke check."""
    return [
        {"label": "FAKE", "probs": [0.82, 0.10, 0.08]},
        {"label": "FAKE", "probs": [0.71, 0.18, 0.11]},
        {"label": "FAKE", "probs": [0.55, 0.30, 0.15]},
        {"label": "FAKE", "probs": [0.40, 0.35, 0.25]},
        {"label": "REAL", "probs": [0.12, 0.78, 0.10]},
        {"label": "REAL", "probs": [0.08, 0.70, 0.22]},
        {"label": "REAL", "probs": [0.20, 0.55, 0.25]},
        {"label": "REAL", "probs": [0.30, 0.45, 0.25]},
        {"label": "UNVERIFIED", "probs": [0.20, 0.20, 0.60]},
        {"label": "UNVERIFIED", "probs": [0.25, 0.15, 0.60]},
        {"label": "UNVERIFIED", "probs": [0.35, 0.25, 0.40]},
        {"label": "UNVERIFIED", "probs": [0.40, 0.30, 0.30]},
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="JSONL with label + probs")
    source.add_argument("--demo", action="store_true", help="run on deterministic synthetic rows")
    parser.add_argument("--alpha", type=float, default=0.10, help="conformal miscoverage target")
    parser.add_argument("--output", type=Path, help="optional JSON report path")
    args = parser.parse_args()

    rows = _demo_rows() if args.demo else _load(args.input)
    report = evaluate(
        [row["probs"] for row in rows],
        [row["label"] for row in rows],
        alpha=args.alpha,
    )
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
