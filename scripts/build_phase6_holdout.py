"""Build the Phase 6 source-disjoint held-out set and measure the shipped guard.

This is DATA PREPARATION ONLY. It does not train or change any model artifact.
It is invoked once to satisfy court condition 1 (define/measure the gate) and
condition 2 (use licence-cleared data). See the Phase 6 adoption gate.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nlp.contradiction import detect_contradiction, has_negation_cue

OUT = ROOT / "data" / "heldout" / "phase6_contradiction.jsonl"
BASELINE = ROOT / "data" / "processed" / "phase6-baseline.md"
NEGATION_PREFIX = "It is not true that "


def demo_pairs() -> list[dict]:
    from run import DEMO_STORIES

    pairs: list[dict] = []
    for i, story in enumerate(DEMO_STORIES):
        if story.get("label") != "real" or story.get("source_tier", 9) > 1:
            continue
        title = story["title"].strip()
        reference = f"{title} {story.get('content', '').strip()}".strip()
        if has_negation_cue(reference):
            continue
        pairs.append(
            {
                "id": f"demo-neg-{i:02d}",
                "source": "project_demo_stories",
                "claim": NEGATION_PREFIX + title,
                "reference": reference,
                "label": "CONTRADICTION",
            }
        )
        pairs.append(
            {
                "id": f"demo-ctrl-{i:02d}",
                "source": "project_demo_stories",
                "claim": title,
                "reference": reference,
                "label": "NOT_CONTRADICTION",
            }
        )
    return pairs


def vitaminc_pairs(target: int = 200) -> list[dict]:
    """Read the official parquet test split once; no /rows rate limiting.

    Semantics for the shipped query-time guard:
      * SUPPORTS row: evidence makes the claim true.  Negating that claim is
        FALSE -> CONTRADICTION (positive).  The unnegated claim is a control.
      * REFUTES row: evidence makes the claim false.  Negating that claim is
        TRUE -> NOT_CONTRADICTION (control).  This is the false-positive case
        the reviewer found (negated-true reference must not be forced FAKE).
    NOT ENOUGH INFO is excluded: absence of evidence is not a contradiction.
    """
    import pyarrow.parquet as pq

    manifest_url = (
        "https://datasets-server.huggingface.co/parquet?dataset=tals/vitaminc"
    )
    with urllib.request.urlopen(manifest_url, timeout=45) as response:
        manifest = json.load(response)
    test_file = next(
        entry for entry in manifest["parquet_files"]
        if entry.get("split") == "test" and entry.get("config") == "default"
    )
    local = OUT.parent / "_vitaminc_test.parquet"
    urllib.request.urlretrieve(test_file["url"], local)

    pairs: list[dict] = []
    positives = 0
    controls = 0
    seen: set[tuple[str, str, str]] = set()
    for row in pq.read_table(local).to_pylist():
        if positives >= target and controls >= target:
            break
        case_id = str(row.get("case_id", ""))
        claim = (row.get("claim") or "").strip()
        evidence = (row.get("evidence") or "").strip()
        label = row.get("label")
        if not claim or not evidence or label not in {"SUPPORTS", "REFUTES"}:
            continue
        if has_negation_cue(evidence) or has_negation_cue(claim):
            continue
        base = {
            "source": "tals/vitaminc:test",
            "case_id": case_id,
            "wiki_revision_id": str(row.get("wiki_revision_id", "")),
            "reference": evidence,
        }
        if label == "SUPPORTS":
            if positives < target:
                key = ("pos", claim.casefold(), evidence.casefold())
                if key not in seen:
                    seen.add(key)
                    pairs.append({
                        **base,
                        "id": f"vitaminc-test-{case_id}-SUPPORTS-NEG",
                        "claim": NEGATION_PREFIX + claim,
                        "label": "CONTRADICTION",
                    })
                    positives += 1
            if controls < target:
                key = ("ctrl", claim.casefold(), evidence.casefold())
                if key not in seen:
                    seen.add(key)
                    pairs.append({
                        **base,
                        "id": f"vitaminc-test-{case_id}-SUPPORTS-CTRL",
                        "claim": claim,
                        "label": "NOT_CONTRADICTION",
                    })
                    controls += 1
        elif controls < target:
            key = ("ref-neg", claim.casefold(), evidence.casefold())
            if key not in seen:
                seen.add(key)
                pairs.append({
                    **base,
                    "id": f"vitaminc-test-{case_id}-REFUTES-NEG",
                    "claim": NEGATION_PREFIX + claim,
                    "label": "NOT_CONTRADICTION",
                })
                controls += 1
    return pairs


def main() -> None:
    pairs = demo_pairs() + vitaminc_pairs()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(json.dumps(pair, ensure_ascii=False, sort_keys=True) + "\n")

    counts: Counter[str] = Counter()
    per_source: dict[str, Counter[str]] = {}
    for pair in pairs:
        predicted = detect_contradiction(pair["claim"], pair["reference"])
        positive = pair["label"] == "CONTRADICTION"
        key = ("TP" if positive and predicted else
               "FN" if positive else
               "FP" if predicted else "TN")
        counts[key] += 1
        source = pair["source"]
        per_source.setdefault(source, Counter())[key] += 1

    precision = counts["TP"] / (counts["TP"] + counts["FP"]) if counts["TP"] + counts["FP"] else 0.0
    recall = counts["TP"] / (counts["TP"] + counts["FN"]) if counts["TP"] + counts["FN"] else 0.0
    fpr = counts["FP"] / (counts["FP"] + counts["TN"]) if counts["FP"] + counts["TN"] else 0.0

    lines = [
        "# Phase 6 guard baseline (measured, not estimated)",
        "",
        f"Held-out set: `{OUT.relative_to(ROOT)}` — {len(pairs)} rows, "
        f"{sum(1 for p in pairs if p['label'] == 'CONTRADICTION')} contradiction pairs.",
        "Built by `scripts/build_phase6_holdout.py`; no training data was used.",
        "",
        "Label construction: SUPPORTS -> negated claim is CONTRADICTION (positive) and "
        "unnegated claim is a control; REFUTES -> negated claim is a control "
        "(negating a refuted claim makes it true). NOT ENOUGH INFO excluded. "
        "This supersedes the earlier inverted construction and its baseline numbers.",
        "",
        "| Slice | TP | FP | FN | TN | Precision | Recall | Control FPR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for source, counter in per_source.items():
        tp, fp, fn, tn = (counter[k] for k in ("TP", "FP", "FN", "TN"))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        rate = fp / (fp + tn) if fp + tn else 0.0
        lines.append(
            f"| {source} | {tp} | {fp} | {fn} | {tn} | {prec:.4f} | {rec:.4f} | {rate:.4f} |"
        )
    tp, fp, fn, tn = (counts[k] for k in ("TP", "FP", "FN", "TN"))
    lines += [
        f"| **Total** | {tp} | {fp} | {fn} | {tn} | {precision:.4f} | {recall:.4f} | {fpr:.4f} |",
        "",
        "The shipped guard is intentionally conservative. A trained layer may only be adopted "
        "if it raises recall on the CONTRADICTION pairs **without** raising FP above the "
        "limits described by the Phase 6 adoption gate.",
        "",
        "Not included: XNLI (licence UNKNOWN — rejected), Telugu (no verified contradiction set).",
    ]
    BASELINE.parent.mkdir(parents=True, exist_ok=True)
    BASELINE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(pairs)} rows)")
    print(f"wrote {BASELINE.relative_to(ROOT)}")
    print(f"guard: TP={tp} FP={fp} FN={fn} TN={tn} precision={precision:.4f} recall={recall:.4f} fpr={fpr:.4f}")


if __name__ == "__main__":
    main()
