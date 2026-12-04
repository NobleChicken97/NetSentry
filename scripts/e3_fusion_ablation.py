"""E3 fusion ablation: how much does each signal weight matter?

Samples 400 labeled rows (200 fake / 200 real, fixed seed) from
data/datasets/combined_train.csv, wraps each as a single-item StoryCluster
with a neutral Tier-2 source (no Tier-0 override, no source gate), and runs
FakeNewsDetector under 5 weight configs (full + each weight zeroed with the
rest rescaled). Writes data/processed/e3_ablation.json.

Run with RAG disabled (Qdrant is down in this env):
  $env:RAG_ENABLED="false"; .venv311/Scripts/python.exe scripts/e3_fusion_ablation.py
"""
import asyncio
import csv
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ["RAG_ENABLED"] = "false"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import models.detector as det
from core.deduplicator import StoryCluster
from sources.fetcher import NewsItem

BASE_W = {
    "content": det.WEIGHT_CONTENT,
    "temporal": det.WEIGHT_TEMPORAL,
    "source": det.WEIGHT_SOURCE,
    "cross": det.WEIGHT_CROSS_SOURCE,
}
assert abs(sum(BASE_W.values()) - 1.0) < 1e-9, BASE_W

CONFIGS = {"full": dict(BASE_W)}
for key in BASE_W:
    cfg = {k: (0.0 if k == key else v) for k, v in BASE_W.items()}
    s = sum(cfg.values())
    CONFIGS[f"no_{key}"] = {k: v / s for k, v in cfg.items()}


def make_cluster(text: str, idx: int) -> StoryCluster:
    now = datetime.now(timezone.utc)
    item = NewsItem(
        id=f"e3-{idx}",
        title=text[:120],
        content=text,
        url=f"https://example.invalid/e3/{idx}",
        source_key="toi",
        source_name="Times of India",
        source_credibility=0.65,
        source_tier=2,
        published_at=now,
        language="en",
        rag_language_coverage="none",
        label=None,
    )
    return StoryCluster(cluster_id=item.id, items=[item])


async def run_config(rows: list[tuple[str, str]], weights: dict) -> dict:
    det.WEIGHT_CONTENT = weights["content"]
    det.WEIGHT_TEMPORAL = weights["temporal"]
    det.WEIGHT_SOURCE = weights["source"]
    det.WEIGHT_CROSS_SOURCE = weights["cross"]
    detector = det.FakeNewsDetector()
    tp = fp = tn = fn = 0
    skipped = 0
    for idx, (text, label) in enumerate(rows):
        try:
            res = await detector.detect(make_cluster(text, idx))
        except Exception:
            skipped += 1
            continue
        pred_fake = res.label == "FAKE"
        want_fake = label == "fake"
        tp += pred_fake and want_fake
        fp += pred_fake and not want_fake
        tn += (not pred_fake) and (not want_fake)
        fn += (not pred_fake) and want_fake
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    f1_fake = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    prec_r = tn / (tn + fn) if (tn + fn) else 0.0
    f1_real = 2 * prec_r * tnr / (prec_r + tnr) if (prec_r + tnr) else 0.0
    return {
        "weights": {k: round(v, 4) for k, v in weights.items()},
        "n": tp + fp + tn + fn,
        "skipped": skipped,
        "accuracy": round((tp + tn) / (tp + fp + tn + fn), 4),
        "macro_f1": round((f1_fake + f1_real) / 2, 4),
        "f1_fake": round(f1_fake, 4),
        "f1_real": round(f1_real, 4),
    }


async def main() -> int:
    with open(ROOT / "data/datasets/combined_train.csv", encoding="utf-8") as fh:
        all_rows = [(r["text"], r["label"]) for r in csv.DictReader(fh) if r.get("text") and r.get("label") in ("fake", "real")]
    rng = random.Random(7)
    fakes = [r for r in all_rows if r[1] == "fake"]
    reals = [r for r in all_rows if r[1] == "real"]
    rows = rng.sample(fakes, 200) + rng.sample(reals, 200)
    rng.shuffle(rows)
    out = {"sample": len(rows), "seed": 7, "configs": {}}
    for name, weights in CONFIGS.items():
        out["configs"][name] = await run_config(rows, weights)
        print(name, out["configs"][name], flush=True)
    with open(ROOT / "data/processed/e3_ablation.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
