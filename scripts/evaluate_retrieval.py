"""Compare multilingual encoders on the retrieval probe.

The probe is built by ``scripts/build_retrieval_probe.py``. Each encoder ranks
the 50 demo stories for every perturbed query; the script reports recall@1/5/10
and MRR overall, per language, and per perturbation category.

E5 models use the required "query: " / "passage: " prefixes; MiniLM does not.

Usage:
  python scripts/evaluate_retrieval.py
  python scripts/evaluate_retrieval.py --models sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 intfloat/multilingual-e5-small
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.retrieval import retrieval_metrics

DEFAULT_MODELS = [
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "intfloat/multilingual-e5-small",
]


def _prefixes(model_name: str) -> tuple[str, str]:
    if "e5" in model_name.lower():
        return "query: ", "passage: "
    return "", ""


def _group_metrics(similarity: np.ndarray, gold: list[int], groups: list[str]) -> dict:
    result: dict[str, dict] = {}
    for group in sorted({value for value in groups if value}):
        indices = [index for index, value in enumerate(groups) if value == group]
        result[group] = retrieval_metrics(
            similarity[indices],
            [gold[index] for index in indices],
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--probe",
        type=Path,
        default=ROOT / "data" / "processed" / "retrieval_probe.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "processed" / "retrieval_report.json",
    )
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    probe = json.loads(args.probe.read_text(encoding="utf-8"))
    corpus = probe["corpus"]
    queries = probe["queries"]
    corpus_index = {item["id"]: index for index, item in enumerate(corpus)}
    gold = [corpus_index[query["gold_id"]] for query in queries]
    languages = [query.get("language") or "unknown" for query in queries]
    categories = [query.get("category") or "unknown" for query in queries]

    report = {
        "probe": str(args.probe),
        "n_queries": len(queries),
        "n_candidates": len(corpus),
        "models": {},
    }

    for model_name in args.models:
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name, device="cpu")
            query_prefix, passage_prefix = _prefixes(model_name)
            corpus_vectors = model.encode(
                [passage_prefix + item["text"] for item in corpus],
                batch_size=args.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            query_vectors = model.encode(
                [query_prefix + query["query"] for query in queries],
                batch_size=args.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            similarity = np.asarray(query_vectors) @ np.asarray(corpus_vectors).T
            report["models"][model_name] = {
                "overall": retrieval_metrics(similarity, gold),
                "by_language": _group_metrics(similarity, gold, languages),
                "by_category": _group_metrics(similarity, gold, categories),
            }
            overall = report["models"][model_name]["overall"]
            print(
                f"{model_name}: recall@1={overall['recall@1']:.3f} "
                f"recall@5={overall['recall@5']:.3f} "
                f"recall@10={overall['recall@10']:.3f} mrr={overall['mrr']:.3f}"
            )
        except Exception as exc:
            report["models"][model_name] = {"error": str(exc)}
            print(f"{model_name}: ERROR {exc}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
