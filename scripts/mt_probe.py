"""MT probe v3: NLLB-200 direct generate() (no pipeline — v5 dropped task aliases)."""
import csv
import json
import time
from pathlib import Path

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import torch

MODEL = "facebook/nllb-200-distilled-600M"
LANGS = {"hi": "hin_Deva", "ta": "tam_Taml", "bn": "ben_Beng"}

with open("data/datasets/combined_train.csv", encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh))
en = [r for r in rows if r.get("language") == "en"][:40]
print(f"loading {MODEL} ...", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, use_safetensors=True)
model.eval()
print("translating ...", flush=True)
t0 = time.time()
out = {lg: [] for lg in LANGS}
with torch.no_grad():
    for r in en:
        inputs = tok(r["text"], return_tensors="pt", truncation=True, max_length=128)
        inputs = {k: v for k, v in inputs.items() if k in ("input_ids", "attention_mask")}
        # NLLB source-language token on encoder input
        inputs["input_ids"][0, 0] = tok.convert_tokens_to_ids("eng_Latn")
        for lg, tgt in LANGS.items():
            gen = model.generate(
                **inputs, forced_bos_token_id=tok.convert_tokens_to_ids(tgt),
                max_new_tokens=128, num_beams=1,
            )
            out[lg].append({
                "text": tok.decode(gen[0], skip_special_tokens=True),
                "label": r["label"], "language": lg, "src": "nllb-mt",
            })
print(f"done {time.time()-t0:.0f}s", flush=True)
Path("data/processed").mkdir(parents=True, exist_ok=True)
Q, SQ = chr(34), chr(39)
for lg, recs in out.items():
    lines = [f"{Q}{t['text'].replace(Q, SQ)}{Q},{t['label']},{lg}" for t in recs]
    Path(f"data/datasets/mt_en_{lg}.csv").write_text(
        "text,label,language\n" + "\n".join(lines) + "\n", encoding="utf-8")
with open("data/processed/mt_probe.json", "w") as fh:
    json.dump({lg: len(v) for lg, v in out.items()}, fh, indent=1)
print("OK", {lg: len(v) for lg, v in out.items()}, flush=True)
