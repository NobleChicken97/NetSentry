from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

from _bootstrap import bootstrap_src

bootstrap_src()

from graph.builder import build_temporal_graph
from ml.data.temporal_dataset import build_temporal_examples
from ml.data.truncate import truncate_by_time
from ml.eval.loeo import build_loeo_splits
from ml.eval.virality import assign_virality_bins
from ml.temporal.inference import infer_temporal_graph
from ml.temporal.tgn import TGNEncoder, _evaluate, _require_torch, _train_loop
from ml.temporal.heads import MultiTaskHead

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_PATH = PROJECT_ROOT / "data" / "processed" / "pheme_cache.pkl"
DEFAULT_BASELINE_PATH = PROJECT_ROOT / "data" / "processed" / "baseline_metrics.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "temporal_benchmark.json"
WINDOW_MINUTES = 30
DEFAULT_MAX_EXAMPLES = 20
DEFAULT_EPOCHS = 1


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a bounded temporal benchmark.")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--max-examples", type=int, default=DEFAULT_MAX_EXAMPLES)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    return parser.parse_args()


def _load_threads(cache_path: Path) -> list[dict]:
    if not cache_path.is_file():
        raise FileNotFoundError(f"PHEME cache not found: {cache_path}")
    with cache_path.open("rb") as handle:
        return pickle.load(handle)


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _mean_metrics(results: list[dict]) -> dict[str, float]:
    if not results:
        return {}
    keys = ("macro_f1", "accuracy", "mae", "ece")
    return {
        key: sum(float(result["metrics"][key]) for result in results) / len(results)
        for key in keys
    }


def _train_bounded_tgn(
    threads: list[dict], *, max_examples: int, epochs: int
) -> list[dict]:
    torch, nn = _require_torch()
    labeled_threads = assign_virality_bins(threads)
    splits = build_loeo_splits(labeled_threads)
    results: list[dict] = []

    for split in splits:
        train_examples = build_temporal_examples(
            split["train"], window_type="time", window_value=WINDOW_MINUTES
        )[:max_examples]
        test_examples = build_temporal_examples(
            split["test"], window_type="time", window_value=WINDOW_MINUTES
        )[:max_examples]
        if not train_examples or not test_examples:
            continue

        sample_data = train_examples[0]["data"]
        encoder = TGNEncoder(
            node_feature_dim=sample_data.x.shape[1],
            edge_feature_dim=sample_data.msg.shape[1],
        )
        head = MultiTaskHead(input_dim=encoder.node_proj.out_features, num_classes=3)
        optimizer = torch.optim.Adam(
            list(encoder.parameters()) + list(head.parameters()), lr=1e-3
        )
        _train_loop(
            encoder,
            head,
            train_examples,
            optimizer,
            nn.CrossEntropyLoss(),
            nn.MSELoss(),
            epochs=epochs,
            reg_weight=0.1,
            device="cpu",
        )
        metrics = _evaluate(encoder, head, test_examples, device="cpu")
        results.append(
            {
                "held_out_event": split["held_out_event"],
                "window_type": "time",
                "window_value": WINDOW_MINUTES,
                "train_count": len(train_examples),
                "test_count": len(test_examples),
                "metrics": metrics,
            }
        )

    return results


def _heuristic_summary(threads: list[dict], *, max_examples: int) -> dict:
    labeled_threads = assign_virality_bins(threads)
    splits = build_loeo_splits(labeled_threads)
    split_results: list[dict] = []

    for split in splits:
        risks_by_class: dict[int, list[float]] = {}
        for thread in split["test"][:max_examples]:
            snapshot = dict(thread)
            snapshot["events"] = truncate_by_time(
                thread.get("events") or [], minutes=WINDOW_MINUTES
            )
            graph = build_temporal_graph(snapshot)
            signals = infer_temporal_graph(graph)
            target = thread.get("virality_class")
            if target is None:
                continue
            risks_by_class.setdefault(int(target), []).append(signals.temporal_score)
        split_results.append(
            {
                "held_out_event": split["held_out_event"],
                "example_count": sum(len(values) for values in risks_by_class.values()),
                "mean_risk_by_class": {
                    str(target): sum(values) / len(values)
                    for target, values in sorted(risks_by_class.items())
                    if values
                },
            }
        )

    return {
        "window_type": "time",
        "window_value": WINDOW_MINUTES,
        "max_examples_per_split": max_examples,
        "splits": split_results,
        "note": "Risk is a ranking signal, not a calibrated class probability.",
    }


def _baseline_for_window(report: dict[str, Any] | None) -> dict:
    if report is None:
        return {"available": False}
    results = [
        result
        for result in report.get("results", [])
        if result.get("window_type") == "time"
        and result.get("window_value") == WINDOW_MINUTES
    ]
    return {
        "available": bool(results),
        "results": results,
        "summary": _mean_metrics(results),
    }


def run_benchmark(
    *,
    cache_path: Path,
    baseline_path: Path,
    output_path: Path,
    max_examples: int,
    epochs: int,
) -> dict:
    if max_examples < 1 or epochs < 1:
        raise ValueError("max_examples and epochs must be positive")
    threads = _load_threads(cache_path)
    baseline = _baseline_for_window(_load_json(baseline_path))
    tgn_results = _train_bounded_tgn(
        threads, max_examples=max_examples, epochs=epochs
    )
    report = {
        "status": "bounded_benchmark",
        "config": {
            "cache_path": str(cache_path),
            "baseline_path": str(baseline_path),
            "window_type": "time",
            "window_value": WINDOW_MINUTES,
            "max_examples_per_split": max_examples,
            "epochs": epochs,
            "device": "cpu",
        },
        "baseline": baseline,
        "tgn": {
            "source": "in-process bounded TGN training",
            "results": tgn_results,
            "summary": _mean_metrics(tgn_results),
        },
        "heuristic": _heuristic_summary(threads, max_examples=max_examples),
        "limitations": [
            "The TGN smoke run is capped per LOEO split and is not a final model claim.",
            "The production heuristic emits a risk score, not a calibrated class probability.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    args = _parse_args()
    report = run_benchmark(
        cache_path=args.cache,
        baseline_path=args.baseline,
        output_path=args.output,
        max_examples=args.max_examples,
        epochs=args.epochs,
    )
    print(
        f"Bounded temporal benchmark complete: "
        f"{len(report['tgn']['results'])} LOEO splits -> {args.output}"
    )


if __name__ == "__main__":
    main()
