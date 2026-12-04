"""Batched NLLB translation: 500 EN rows -> hi/ta/bn (~1500 rows). Run in background."""
import csv
import json
import time

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import torch

MODEL = "facebook/nllb-200-distilled-600M"
LANGS = {"hi": "hin_Deva", "ta": "tam_Taml", "bn": "ben_Beng"}
N, BATCH = 500, 8

with open("data/datasets/combined_train.csv", encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh))
en = [r for r in rows if r.get("language") == "en"][:N]
print(f"loaded {len(en)} EN rows", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, use_safetensors=True)
model.eval()
t0 = time.time()
out = {lg: [] for lg in LANGS}
with torch.no_grad():
    for i in range(0, len(en), BATCH):
        chunk = en[i:i + BATCH]
        enc = tok([r["text"] for r in chunk], return_tensors="pt",
                  padding=True, truncation=True, max_length=128)
        enc["input_ids"][:, 0] = tok.convert_tokens_to_ids("eng_Latn")
        for lg, tgt in LANGS.items():
            gen = model.generate(**enc,
                                 forced_bos_token_id=tok.convert_tokens_to_ids(tgt),
                                 max_new_tokens=128, num_beams=1)
            for r, g in zip(chunk, gen, strict=False):
                out[lg].append({"text": tok.decode(g, skip_special_tokens=True),
                                "label": r["label"], "language": lg, "src": "nllb-mt"})
        if (i // BATCH) % 10 == 0:
            print(f"batch {i//BATCH} {(time.time()-t0)/60:.1f}min", flush=True)
print(f"done {(time.time()-t0)/60:.1f}min", flush=True)
for lg, recs in out.items():
    with open(f"data/datasets/mt_en_{lg}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["text", "label", "language", "src"])
        w.writeheader()
        w.writerows({"text": t["text"], "label": t["label"],
                     "language": lg, "src": "nllb-mt"} for t in recs)
with open("data/processed/mt_probe.json", "w") as fh:
    json.dump({lg: len(v) for lg, v in out.items()}, fh, indent=1)
print("OK", {lg: len(v) for lg, v in out.items()}, flush=True)
