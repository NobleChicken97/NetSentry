"""Train a CANDIDATE Phase 6 contradiction layer — experiment only.

This script does NOT change application code or adopt a model. It trains a small
logistic decision layer on licence-cleared VitaminC TRAIN pairs using the
project's frozen multilingual MiniLM embeddings, then evaluates it on the
frozen, human/subagent-reviewed held-out set.

Adoption happens only if the Phase 6 gate passes and the user approves the
change. The guard baseline is written next to this script's output.
"""

from __future__ import annotations

import json
import math
import os
import sys
import urllib.request
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import joblib
import numpy as np
import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import EMBEDDING_MODEL
from nlp.contradiction import detect_contradiction, has_negation_cue

HELD_OUT = ROOT / "data" / "heldout" / "phase6_contradiction_reviewed.jsonl"
CACHE = ROOT / "data" / "heldout"
CANDIDATE = ROOT / "models" / "trained" / "phase6_candidate.joblib"
EVAL_DOC = ROOT / "data" / "processed" / "phase6-candidate-eval.md"
NEGATION_PREFIX = "It is not true that "
MAX_POS = 3000
MAX_CTRL = 3000


def wilson_lb(tp: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 0.0
    p = tp / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return center - half


def load_train_pairs(test_case_ids: set[str]) -> tuple[list[str], list[str], list[int]]:
    manifest_url = "https://datasets-server.huggingface.co/parquet?dataset=tals/vitaminc"
    local_manifest = CACHE / "_vitaminc_manifest.json"
    if local_manifest.exists():
        manifest = json.loads(local_manifest.read_text(encoding="utf-8"))
    else:
        with urllib.request.urlopen(manifest_url, timeout=45) as response:
            manifest = json.load(response)
        local_manifest.write_text(json.dumps(manifest), encoding="utf-8")
    train_file = next(
        entry for entry in manifest["parquet_files"]
        if entry.get("split") == "train" and entry.get("config") == "default"
    )
    local = CACHE / "_vitaminc_train.parquet"
    if not local.exists():
        urllib.request.urlretrieve(train_file["url"], local)

    claims: list[str] = []
    refs: list[str] = []
    labels: list[int] = []
    seen: set[tuple[int, str, str]] = set()
    pos = ctrl = 0
    for row in pq.read_table(local).to_pylist():
        if pos >= MAX_POS and ctrl >= MAX_CTRL:
            break
        case_id = str(row.get("case_id", ""))
        if case_id in test_case_ids:
            continue
        claim = (row.get("claim") or "").strip()
        evidence = (row.get("evidence") or "").strip()
        label = row.get("label")
        if not claim or not evidence or label not in {"SUPPORTS", "REFUTES"}:
            continue
        if has_negation_cue(claim) or has_negation_cue(evidence):
            continue
        if label == "SUPPORTS":
            candidates = [(NEGATION_PREFIX + claim, 1), (claim, 0)]
        else:
            # Negating a claim the evidence refutes makes it true: control.
            candidates = [(NEGATION_PREFIX + claim, 0)]
        for text, y in candidates:
            key = (y, text.casefold(), evidence.casefold())
            if key in seen:
                continue
            seen.add(key)
            if y == 1 and pos >= MAX_POS:
                continue
            if y == 0 and ctrl >= MAX_CTRL:
                continue
            claims.append(text)
            refs.append(evidence)
            labels.append(y)
            if y == 1:
                pos += 1
            else:
                ctrl += 1
    return claims, refs, labels


def pair_features(model: SentenceTransformer, claims: list[str], refs: list[str]) -> np.ndarray:
    a = model.encode(claims, batch_size=64, convert_to_numpy=True, normalize_embeddings=True)
    b = model.encode(refs, batch_size=64, convert_to_numpy=True, normalize_embeddings=True)
    return np.concatenate([a, b, np.abs(a - b), a * b], axis=1)


def confusion(y_true: list[int], y_pred: list[int]) -> tuple[int, int, int, int]:
    tp = sum(t == 1 and p == 1 for t, p in zip(y_true, y_pred, strict=False))
    fp = sum(t == 0 and p == 1 for t, p in zip(y_true, y_pred, strict=False))
    fn = sum(t == 1 and p == 0 for t, p in zip(y_true, y_pred, strict=False))
    tn = sum(t == 0 and p == 0 for t, p in zip(y_true, y_pred, strict=False))
    return tp, fp, fn, tn


def main() -> None:
    held = [json.loads(line) for line in HELD_OUT.open(encoding="utf-8") if line.strip()]
    y_true = [1 if r["label"] == "CONTRADICTION" else 0 for r in held]
    test_case_ids = {str(r.get("case_id", "")) for r in held if r.get("case_id")}
    print(f"held-out: {len(held)} rows, {sum(y_true)} positives, {len(test_case_ids)} case ids")

    train_claims, train_refs, train_labels = load_train_pairs(test_case_ids)
    print(f"train: {len(train_labels)} pairs, positives={sum(train_labels)}")

    embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    X_train = pair_features(embedder, train_claims, train_refs)
    X_test = pair_features(embedder, [r["claim"] for r in held], [r["reference"] for r in held])

    clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
    clf.fit(X_train, np.array(train_labels))
    proba = clf.predict_proba(X_test)[:, 1]
    y_pred = [int(p >= 0.5) for p in proba]
    tp, fp, fn, tn = confusion(y_true, y_pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0

    guard_pred = [int(detect_contradiction(r["claim"], r["reference"])) for r in held]
    gtp, gfp, gfn, gtn = confusion(y_true, guard_pred)
    gprec = gtp / (gtp + gfp) if gtp + gfp else 0.0
    grec = gtp / (gtp + gfn) if gtp + gfn else 0.0
    gfpr = gfp / (gfp + gtn) if gfp + gtn else 0.0

    CANDIDATE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": clf,
        "embedding_model": EMBEDDING_MODEL,
        "features": "concat(claim_emb, ref_emb, abs_diff, product)",
        "train_source": "tals/vitaminc:train (CC BY-SA 3.0)",
        "n_train": len(train_labels),
        "threshold": 0.5,
    }, CANDIDATE)

    lines = [
        "# Phase 6 candidate evaluation (NOT adopted until gate passes)",
        "",
        f"Frozen reviewed set: `{HELD_OUT.relative_to(ROOT)}` — {len(held)} rows, "
        f"{sum(y_true)} contradictions, {len(y_true) - sum(y_true)} controls.",
        f"Training data: VitaminC **train** split, {len(train_labels)} pairs "
        f"({sum(train_labels)} positives), licence CC BY-SA 3.0; case ids disjoint from H.",
        f"Embeddings: frozen `{EMBEDDING_MODEL}`; logistic regression on "
        "`[claim, evidence, |diff|, product]`. Candidate artifact: "
        f"`{CANDIDATE.relative_to(ROOT)}` (not wired into the product).",
        "",
        "| Decision layer | TP | FP | FN | TN | Precision | Wilson LB | Recall | Control FPR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Shipped guard | {gtp} | {gfp} | {gfn} | {gtn} | {gprec:.4f} | "
        f"{wilson_lb(gtp, gtp + gfp):.4f} | {grec:.4f} | {gfpr:.4f} |",
        f"| Candidate layer | {tp} | {fp} | {fn} | {tn} | {precision:.4f} | "
        f"{wilson_lb(tp, tp + fp):.4f} | {recall:.4f} | {fpr:.4f} |",
        "",
        "Gate: precision >= 0.95, Wilson LB >= 0.90, control FPR <= 0.05, "
        "recall above guard, full suite green, and a one-line statement of added value. "
        "No adoption until all pass and the user approves.",
        "",
    ]
    EVAL_DOC.parent.mkdir(parents=True, exist_ok=True)
    EVAL_DOC.write_text("\n".join(lines), encoding="utf-8")
    print(f"guard: TP={gtp} FP={gfp} FN={gfn} TN={gtn} precision={gprec:.4f} recall={grec:.4f} fpr={gfpr:.4f}")
    print(f"candidate: TP={tp} FP={fp} FN={fn} TN={tn} precision={precision:.4f} recall={recall:.4f} fpr={fpr:.4f}")
    print(f"wrote {CANDIDATE.relative_to(ROOT)} and {EVAL_DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
