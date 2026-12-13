"""Evaluate the content classifier's calibration on its exact held-out split.

The shipped classifier was trained on 80% of ``combined_train.csv`` with
``random_state=42`` and a stratified split; this script recreates that split,
embeds only the held-out rows, and reports ECE, Brier, risk-coverage/AURC, and
conformal coverage for the binary fake/real classifier.

The three-class calibrator is used for consistency with the product, with a
structurally zero UNVERIFIED column. The report says so explicitly.

Usage:
  python scripts/evaluate_content_calibration.py
  python scripts/evaluate_content_calibration.py --output data/processed/content_calibration_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.calibration import evaluate
from models.train_classifier import _load_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "data" / "datasets" / "combined_train.csv",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=ROOT / "models" / "trained" / "content_classifier.joblib",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "processed" / "content_calibration_report.json",
    )
    parser.add_argument("--eval-split", type=float, default=0.2)
    parser.add_argument("--alpha", type=float, default=0.10)
    args = parser.parse_args()

    texts, labels = _load_dataset(args.input)
    indices = np.arange(len(labels))
    _, test_indices, _, test_labels = train_test_split(
        indices,
        labels,
        test_size=args.eval_split,
        random_state=42,
        stratify=labels,
    )

    artifact = joblib.load(args.model)
    classifier = artifact["classifier"]
    model_name = artifact.get("model_name", "paraphrase-multilingual-MiniLM-L12-v2")
    fake_label = artifact.get("fake_label", "fake")

    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(model_name)
    test_texts = [texts[index] for index in test_indices]
    embeddings = encoder.encode(
        test_texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    raw = classifier.predict_proba(embeddings)
    classes = list(classifier.classes_)
    fake_index = classes.index(fake_label)
    p_fake = np.clip(raw[:, fake_index], 0.0, 1.0)
    p_real = 1.0 - p_fake
    three_class = np.column_stack([p_fake, p_real, np.zeros_like(p_fake)])
    expected = ["FAKE" if label == "fake" else "REAL" for label in test_labels]

    report = evaluate(three_class, expected, alpha=args.alpha)
    report.update(
        {
            "source": str(args.input),
            "model": str(args.model),
            "model_name": model_name,
            "eval_split": args.eval_split,
            "test_rows": int(len(test_labels)),
            "train_rows": int(len(labels) - len(test_labels)),
            "note": (
                "Binary content classifier mapped to the three product classes; "
                "the UNVERIFIED column is structurally zero and abstention here "
                "means FAKE/REAL ambiguity, not the product's evidence gate."
            ),
        }
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
