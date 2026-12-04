"""TGN-style temporal encoder and training loop."""
from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Any, Iterable

from ml.data.baseline_dataset import build_baseline_examples
from ml.data.temporal_dataset import build_temporal_examples
from ml.eval.loeo import build_loeo_splits
from ml.eval.metrics import compute_metrics
from ml.eval.virality import assign_virality_bins
from ml.temporal.heads import MultiTaskHead

LOGGER = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_PATH = _REPO_ROOT / "data/processed/pheme_cache.pkl"
DEFAULT_OUTPUT_PATH = _REPO_ROOT / "data/processed/tgn_metrics.json"
DEFAULT_CONFIG_PATH = _REPO_ROOT / "config/ml_default.yaml"
DEFAULT_TIME_WINDOWS = [30, 60, 120]
DEFAULT_COUNT_WINDOWS = [10, 25, 50]


class TGNEncoder:
    """Simple TGN-style encoder with GRU memory updates."""

    def __init__(
        self,
        *,
        node_feature_dim: int,
        edge_feature_dim: int,
        hidden_dim: int = 64,
        time_dim: int = 16,
    ) -> None:
        torch, nn = _require_torch()
        self._torch = torch
        self.node_proj = nn.Linear(node_feature_dim, hidden_dim)
        self.time_encoder = TimeEncoder(time_dim)
        self.message_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_feature_dim + time_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.readout = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU())

    def parameters(self):
        return list(self.node_proj.parameters()) + list(self.time_encoder.parameters()) + list(
            self.message_mlp.parameters()
        ) + list(self.gru.parameters()) + list(self.readout.parameters())

    def train(self, mode: bool = True) -> None:
        self.node_proj.train(mode)
        self.time_encoder.train(mode)
        self.message_mlp.train(mode)
        self.gru.train(mode)
        self.readout.train(mode)

    def eval(self) -> None:
        self.train(False)

    def to(self, device: str) -> "TGNEncoder":
        self.node_proj.to(device)
        self.time_encoder.to(device)
        self.message_mlp.to(device)
        self.gru.to(device)
        self.readout.to(device)
        return self

    def __call__(self, data: Any) -> Any:
        torch = self._torch
        x = data.x
        if x.numel() == 0:
            return torch.zeros((self.node_proj.out_features,), dtype=torch.float32)

        memory = self.node_proj(x)
        if data.t.numel() == 0:
            return self.readout(memory.mean(dim=0))

        order = torch.argsort(data.t)
        for edge_index in order.tolist():
            src = int(data.src[edge_index])
            dst = int(data.dst[edge_index])
            t_value = data.t[edge_index].view(1, 1)
            msg = data.msg[edge_index].view(1, -1)

            src_mem = memory[src].view(1, -1)
            dst_mem = memory[dst].view(1, -1)
            time_emb = self.time_encoder(t_value)
            message_input = torch.cat([src_mem, dst_mem, msg, time_emb], dim=-1)
            message = self.message_mlp(message_input)
            updated = self.gru(message, dst_mem)
            memory = memory.index_copy(
                0,
                torch.tensor([dst], device=memory.device, dtype=torch.long),
                updated.view(1, -1),
            )

        graph_embedding = memory.mean(dim=0)
        return self.readout(graph_embedding)


class TimeEncoder:
    """Cosine time encoder."""

    def __init__(self, out_dim: int) -> None:
        torch, nn = _require_torch()
        self._torch = torch
        self.linear = nn.Linear(1, out_dim)

    def parameters(self):
        return list(self.linear.parameters())

    def train(self, mode: bool = True) -> None:
        self.linear.train(mode)

    def eval(self) -> None:
        self.train(False)

    def to(self, device: str) -> "TimeEncoder":
        self.linear.to(device)
        return self

    def __call__(self, t: Any) -> Any:
        return self._torch.cos(self.linear(t))


def train_tgn(
    *,
    cache_path: Path | str = DEFAULT_CACHE_PATH,
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    time_windows: list[int] | None = None,
    count_windows: list[int] | None = None,
    hidden_dim: int = 64,
    epochs: int = 5,
    lr: float = 1e-3,
    reg_weight: float = 0.1,
    device: str = "cpu",
    checkpoint_dir: Path | str | None = None,
    only_splits: list[str] | None = None,
    heartbeat: bool = True,
    use_baseline_features: bool = True,
) -> dict:
    """Train the TGN encoder and write LOEO metrics.

    Incremental resume: when ``checkpoint_dir`` is given, each completed
    (held-out-event, window) combo is recorded to ``tgn_partial.json`` there
    and skipped on re-runs, so a killed run resumes instead of restarting.
    ``only_splits`` restricts training to named held-out events (pilot runs).
    ``heartbeat`` prints a flushed progress line per completed combo.
    ``use_baseline_features`` concatenates the handcrafted baseline
    ``feature_vector`` (joined on ``thread_id``) to the learned embedding
    before the head — hybrid model: proven count/rate signal + learned
    structure. Missing joins fall back to zeros.
    """
    torch, nn = _require_torch()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")
    cache_path = Path(cache_path)
    output_path = Path(output_path)
    config_path = Path(config_path)
    checkpoint_path = Path(checkpoint_dir) / "tgn_partial.json" if checkpoint_dir else None

    time_windows, count_windows = _resolve_windows(
        config_path,
        time_windows=time_windows,
        count_windows=count_windows,
    )

    threads = _load_cache(cache_path)
    labeled_threads = assign_virality_bins(threads)
    splits = build_loeo_splits(labeled_threads)
    if only_splits:
        wanted = set(only_splits)
        splits = [s for s in splits if s["held_out_event"] in wanted]
        if not splits:
            available = sorted({s["held_out_event"] for s in build_loeo_splits(labeled_threads)})
            raise ValueError(f"only_splits={only_splits!r} matched no held-out events; available: {available}")

    done_combos: set[str] = set()
    results: list[dict] = []
    if checkpoint_path and checkpoint_path.exists():
        try:
            prior = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            done_combos = set(prior.get("done", []))
            results = list(prior.get("results", []))
        except (OSError, ValueError):
            done_combos = set()
            results = []

    combos = [
        (split["held_out_event"], window_type, window_value)
        for split in splits
        for window_type, window_value in _iter_windows(time_windows, count_windows)
    ]
    total_combos = len(combos)
    combo_index = 0

    for split in splits:
        for window_type, window_value in _iter_windows(time_windows, count_windows):
            combo_index += 1
            combo_key = f"{split['held_out_event']}|{window_type}|{window_value}"
            if combo_key in done_combos:
                if heartbeat:
                    print(f"[tgn] combo {combo_index}/{total_combos} {combo_key} skipped (checkpoint)", flush=True)
                continue
            train_examples = build_temporal_examples(
                split["train"],
                window_type=window_type,
                window_value=window_value,
            )
            test_examples = build_temporal_examples(
                split["test"],
                window_type=window_type,
                window_value=window_value,
            )

            if not train_examples:
                continue

            feat_dim = 0
            if use_baseline_features:
                base_train = {
                    ex["thread_id"]: list(ex.get("feature_vector") or [])
                    for ex in build_baseline_examples(
                        split["train"],
                        window_type=window_type,
                        window_value=window_value,
                    )
                }
                base_test = {
                    ex["thread_id"]: list(ex.get("feature_vector") or [])
                    for ex in build_baseline_examples(
                        split["test"],
                        window_type=window_type,
                        window_value=window_value,
                    )
                }
                feat_dim = len(next(iter(base_train.values()), []))
                for ex in train_examples:
                    ex["base_features"] = list(base_train.get(ex.get("thread_id")) or [0.0] * feat_dim)
                for ex in test_examples:
                    ex["base_features"] = list(base_test.get(ex.get("thread_id")) or [0.0] * feat_dim)

            sample_data = train_examples[0]["data"]
            encoder = TGNEncoder(
                node_feature_dim=sample_data.x.shape[1],
                edge_feature_dim=sample_data.msg.shape[1],
                hidden_dim=hidden_dim,
            )
            encoder.to(device)
            head = MultiTaskHead(input_dim=hidden_dim + feat_dim, num_classes=3).to(device)

            optimizer = torch.optim.Adam(
                list(encoder.parameters()) + list(head.parameters()),
                lr=lr,
            )
            cls_loss = nn.CrossEntropyLoss()
            reg_loss = nn.SmoothL1Loss()

            _train_loop(
                encoder,
                head,
                train_examples,
                optimizer,
                cls_loss,
                reg_loss,
                epochs=epochs,
                reg_weight=reg_weight,
                feat_dim=feat_dim,
                device=device,
            )

            metrics = _evaluate(encoder, head, test_examples, feat_dim=feat_dim, device=device)
            results.append(
                {
                    "held_out_event": split["held_out_event"],
                    "window_type": window_type,
                    "window_value": window_value,
                    "train_count": len(train_examples),
                    "test_count": len(test_examples),
                    "metrics": metrics,
                }
            )
            LOGGER.info(
                "Split %s | %s=%s | Macro-F1 %.3f | Acc %.3f | MAE %.3f",
                split["held_out_event"],
                window_type,
                window_value,
                metrics["macro_f1"],
                metrics["accuracy"],
                metrics["mae"],
            )
            done_combos.add(combo_key)
            if checkpoint_path:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                checkpoint_path.write_text(
                    json.dumps({"done": sorted(done_combos), "results": results}, indent=2),
                    encoding="utf-8",
                )
            if heartbeat:
                print(
                    f"[tgn] combo {combo_index}/{total_combos} {combo_key} done "
                    f"(macro_f1={metrics['macro_f1']:.3f})",
                    flush=True,
                )

    summary = _summarize_results(results)
    report = {
        "config": {
            "cache_path": str(cache_path),
            "time_windows": time_windows,
            "count_windows": count_windows,
            "hidden_dim": hidden_dim,
            "epochs": epochs,
            "lr": lr,
            "reg_weight": reg_weight,
            "reg_loss": "SmoothL1Loss on log1p(time_to_peak_hours)",
        },
        "results": results,
        "summary": summary,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOGGER.info("Wrote metrics report to %s", output_path)
    return report


def _train_loop(
    encoder: TGNEncoder,
    head: MultiTaskHead,
    examples: list[dict],
    optimizer: Any,
    cls_loss: Any,
    reg_loss: Any,
    *,
    epochs: int,
    reg_weight: float,
    feat_dim: int = 0,
    device: str,
) -> None:
    torch, _ = _require_torch()
    import math

    params = list(encoder.parameters()) + list(head.parameters())
    for _ in range(epochs):
        encoder.train(True)
        head.train(True)
        for example in examples:
            data = example["data"]
            data = _to_device(data, device)
            target_class = example.get("virality_class")
            if target_class is None:
                continue
            target_reg = math.log1p(float(example.get("time_to_peak_hours", 0.0)))

            optimizer.zero_grad()
            embedding = encoder(data)
            embedding = torch.cat(
                [embedding.view(1, -1), _base_features_tensor(example, feat_dim, torch, device)],
                dim=-1,
            )
            logits, reg = head(embedding)
            loss = cls_loss(logits, torch.tensor([int(target_class)], device=logits.device))
            loss = loss + reg_weight * reg_loss(reg.view(-1), torch.tensor([target_reg], device=logits.device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()


def _evaluate(
    encoder: TGNEncoder,
    head: MultiTaskHead,
    examples: list[dict],
    *,
    feat_dim: int = 0,
    device: str,
) -> dict:
    torch, _ = _require_torch()
    import math

    encoder.eval()
    head.eval()

    y_true_class: list[int] = []
    y_pred_class: list[int] = []
    y_pred_proba: list[list[float]] = []
    y_true_reg: list[float] = []
    y_pred_reg: list[float] = []

    with torch.no_grad():
        for example in examples:
            target_class = example.get("virality_class")
            if target_class is None:
                continue
            data = _to_device(example["data"], device)
            embedding = encoder(data)
            embedding = torch.cat(
                [embedding.view(1, -1), _base_features_tensor(example, feat_dim, torch, device)],
                dim=-1,
            )
            logits, reg = head(embedding)
            probabilities = torch.softmax(logits, dim=-1).view(-1).tolist()
            pred_class = int(torch.argmax(logits, dim=-1).item())

            y_true_class.append(int(target_class))
            y_pred_class.append(pred_class)
            y_pred_proba.append(probabilities)
            y_true_reg.append(float(example.get("time_to_peak_hours", 0.0)))
            y_pred_reg.append(float(math.expm1(reg.view(-1).item())))

    return compute_metrics(
        y_true_class=y_true_class,
        y_pred_class=y_pred_class,
        y_true_reg=y_true_reg,
        y_pred_reg=y_pred_reg,
        y_pred_proba=y_pred_proba,
        n_classes=3,
    )


def _base_features_tensor(example: dict, feat_dim: int, torch: Any, device: str) -> Any:
    """Baseline feature row for hybrid concat (zeros when join missed)."""
    vec = example.get("base_features") or [0.0] * feat_dim
    vec = (list(vec) + [0.0] * feat_dim)[:feat_dim] if feat_dim else []
    return torch.tensor([vec], dtype=torch.float32, device=device)


def _to_device(data: Any, device: str) -> Any:
    data.x = data.x.to(device)
    data.src = data.src.to(device)
    data.dst = data.dst.to(device)
    data.t = data.t.to(device)
    data.msg = data.msg.to(device)
    return data


def _load_cache(cache_path: Path) -> list[dict]:
    if not cache_path.exists():
        raise FileNotFoundError(f"Cache not found: {cache_path}")
    with cache_path.open("rb") as cache_file:
        return pickle.load(cache_file)


def _resolve_windows(
    config_path: Path,
    *,
    time_windows: list[int] | None,
    count_windows: list[int] | None,
) -> tuple[list[int], list[int]]:
    resolved_time = list(time_windows) if time_windows is not None else []
    resolved_count = list(count_windows) if count_windows is not None else []

    if resolved_time and resolved_count:
        return resolved_time, resolved_count

    config = _load_config(config_path)
    early_window = config.get("early_window", {}) if isinstance(config, dict) else {}
    resolved_time = resolved_time or list(early_window.get("time_minutes", DEFAULT_TIME_WINDOWS))
    resolved_count = resolved_count or list(early_window.get("interaction_counts", DEFAULT_COUNT_WINDOWS))
    return resolved_time, resolved_count


def _load_config(config_path: Path) -> dict:
    if not config_path.exists():
        return {}
    try:
        import yaml
    except ImportError:
        return {}
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return data or {}


def _iter_windows(time_windows: Iterable[int], count_windows: Iterable[int]) -> Iterable[tuple[str, int]]:
    for minutes in time_windows:
        yield "time", int(minutes)
    for count in count_windows:
        yield "count", int(count)


def _summarize_results(results: Iterable[dict]) -> list[dict]:
    buckets: dict[tuple[str, int], list[dict]] = {}
    for result in results:
        key = (result["window_type"], int(result["window_value"]))
        buckets.setdefault(key, []).append(result)

    summary: list[dict] = []
    for (window_type, window_value), items in sorted(buckets.items()):
        metrics = [item["metrics"] for item in items]
        summary.append(
            {
                "window_type": window_type,
                "window_value": window_value,
                "macro_f1": _mean([metric["macro_f1"] for metric in metrics]),
                "accuracy": _mean([metric["accuracy"] for metric in metrics]),
                "mae": _mean([metric["mae"] for metric in metrics]),
                "ece": _mean([metric["ece"] for metric in metrics if metric.get("ece") is not None]),
                "splits": len(items),
            }
        )
    return summary


def _mean(values: Iterable[float]) -> float:
    values_list = [float(value) for value in values]
    if not values_list:
        return 0.0
    return sum(values_list) / len(values_list)


def _require_torch() -> tuple[Any, Any]:
    try:
        import torch
        from torch import nn
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("torch is required for TGN training") from exc
    return torch, nn
