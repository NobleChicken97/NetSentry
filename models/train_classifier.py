from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import EMBEDDING_MODEL
DEFAULT_INPUT = PROJECT_ROOT / "data" / "datasets" / "combined_train.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "models" / "trained" / "content_classifier.joblib"
DEFAULT_METRICS = PROJECT_ROOT / "data" / "processed" / "content_classifier_metrics.json"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the multilingual content classifier.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--eval-split", type=float, default=0.2)
    parser.add_argument("--model-name", default=EMBEDDING_MODEL)
    return parser.parse_args()


def _load_dataset(path: Path) -> tuple[list[str], list[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Training dataset not found: {path}")

    texts: list[str] = []
    labels: list[str] = []
    aliases = {
        "fake": "fake",
        "false": "fake",
        "misleading": "fake",
        "real": "real",
        "true": "real",
        "verified": "real",
        "non-rumour": "real",  # PHEME weak supervision (2026-10-15)
        "non-rumor": "real",
        "rumour": "fake",  # PHEME weak supervision (2026-10-15)
        "rumor": "fake",
    }
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"text", "label"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("Dataset must contain text and label columns")
        for row in reader:
            text = (row.get("text") or "").strip()
            label = aliases.get((row.get("label") or "").strip().lower())
            if not text or label is None:
                continue
            texts.append(text)
            labels.append(label)

    if not texts:
        raise ValueError("Dataset contains no valid labelled rows")
    if len(set(labels)) < 2:
        raise ValueError("Dataset must contain both fake and real labels")
    return texts, labels


def train(
    input_path: Path,
    output_path: Path,
    model_name: str,
    eval_split: float = 0.2,
    metrics_path: Path | None = None,
) -> Path:
    import joblib
    from sentence_transformers import SentenceTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.model_selection import train_test_split

    texts, labels = _load_dataset(input_path)
    encoder = SentenceTransformer(model_name)
    embeddings = encoder.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    x_train, x_test, y_train, y_test = train_test_split(
        embeddings, labels, test_size=eval_split, random_state=42, stratify=labels
    )
    classifier = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )
    classifier.fit(x_train, y_train)

    y_pred = classifier.predict(x_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    metrics = {
        "schema_version": 1,
        "model_name": model_name,
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "eval_split": eval_split,
        "accuracy": accuracy,
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "per_label": {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
            for label in ("fake", "real")
            if label in report
        },
    }

    print(f"Held-out evaluation ({len(y_test)} test rows):")
    print(f"  accuracy: {accuracy:.4f}")
    print(f"  macro-F1: {metrics['macro_f1']:.4f}")
    for label, m in metrics["per_label"].items():
        print(
            f"  {label}: precision={m['precision']:.4f} "
            f"recall={m['recall']:.4f} f1={m['f1']:.4f}"
        )

    if metrics_path is not None:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with metrics_path.open("w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2)
        print(f"Wrote metrics -> {metrics_path}")

    # Refit on the full dataset for the production artifact.
    final_classifier = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )
    final_classifier.fit(embeddings, labels)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "schema_version": 1,
            "classifier": final_classifier,
            "model_name": model_name,
            "fake_label": "fake",
        },
        output_path,
    )
    print(f"Trained content classifier on {len(texts)} rows -> {output_path}")
    return output_path


def main() -> None:
    args = _parse_args()
    train(args.input, args.output, args.model_name, args.eval_split, args.metrics)


if __name__ == "__main__":
    main()
