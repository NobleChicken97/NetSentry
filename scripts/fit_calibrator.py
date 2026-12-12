"""Fit and evaluate a post-hoc calibrator on a calibration-set JSONL.

The input is the output of ``scripts/build_calibration_set.py`` (or any JSONL
with ``expected_label`` and the five score fields). The script:

1. Runs stratified cross-validation to get out-of-fold probabilities.
2. Reports ECE, classwise ECE, Brier, AURC, and conformal coverage/set size.
3. Fits the final multinomial logistic calibrator on all rows.
4. Saves the model + conformal quantile as one joblib bundle.

Usage:
  python scripts/fit_calibrator.py
  python scripts/fit_calibrator.py --input data/processed/calibration_set.jsonl --alpha 0.10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.calibration import CLASSES, evaluate, conformal_quantile

FEATURES = [
    "final_score",
    "content_score",
    "temporal_score",
    "source_score",
    "cross_source_score",
]


def _load(path: Path) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise SystemExit(f"{path}: no rows")
    matrix = np.asarray([[row[name] for name in FEATURES] for row in rows], dtype=float)
    labels = np.asarray([row["expected_label"] for row in rows])
    return matrix, labels, rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "data" / "processed" / "calibration_set.jsonl",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=ROOT / "data" / "processed" / "calibrator.joblib",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "data" / "processed" / "calibration_report.json",
    )
    parser.add_argument("--alpha", type=float, default=0.10)
    args = parser.parse_args()

    matrix, labels, rows = _load(args.input)
    counts = {name: int((labels == name).sum()) for name in CLASSES}
    minimum = min(counts.values())
    if minimum < 2:
        raise SystemExit(f"each class needs at least 2 rows for CV; got {counts}")

    folds = min(5, minimum)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    base = LogisticRegression(max_iter=1000)
    probabilities = cross_val_predict(base, matrix, labels, cv=cv, method="predict_proba")
    report = evaluate(probabilities, labels, alpha=args.alpha)
    report["class_counts"] = counts
    report["folds"] = folds
    report["features"] = FEATURES
    report["n"] = len(rows)

    final_model = LogisticRegression(max_iter=1000)
    final_model.fit(matrix, labels)
    qhat = conformal_quantile(probabilities, labels, alpha=args.alpha)
    bundle = {
        "model": final_model,
        "feature_names": FEATURES,
        "classes": list(final_model.classes_),
        "alpha": float(args.alpha),
        "qhat": float(qhat),
        "n": len(rows),
    }

    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.model)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"wrote {args.model}")
    print(f"wrote {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
