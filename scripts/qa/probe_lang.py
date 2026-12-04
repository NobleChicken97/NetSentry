"""Probe: is a wrong language coming from the detector, or from downstream in /v1/check?

Compares the in-process `annotate_language` result against the live API for the
same text, so a detector bug and a serialization bug are distinguishable at a
glance. Requires the demo stack to be serving http://localhost:8001.

Not collected by pytest (the filename is not test_*.py) and not run in CI.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nlp.language_detector import annotate_language, detect_language

BASE = "http://localhost:8001"
H = {"X-API-Key": "demo-key-2026", "Content-Type": "application/json"}

SAMPLES = {
    "mr_nohint": "पुण्यात नव्या कर प्रणालीबाबत चुकीची माहिती पसरवली जात आहे.",
    "tamil": "கொரோனா தடுப்பூசி கருவுறுதலைத் தடுக்கிறது என்று வைரல் பதிவு கூறுகிறது",
    "telugu": "ఈ వార్త నిజమా అబద్ధమా అని పరిశీలించి నిర్ధారించండి దయచేసి",
    "gujarati": "આ સમાચાર સાચા છે કે ખોટા તે ચકાસીને જણાવવા વિનંતી છે",
    "bengali": "এই খবরটি সত্যি না মিথ্যা তা যাচাই করে জানান অনুগ্রহ করে",
    "punjabi": "ਕੀ ਇਹ ਖ਼ਬਰ ਸੱਚੀ ਹੈ ਕਿਰਪਾ ਕਰਕੇ ਜਾਂਚ ਕਰਨ ਵਿੱਚ ਮਦਦ ਕਰੋ",
    "hindi": "सोशल मीडिया पर दावा किया जा रहा है कि नए नोटों में चिप लगी है।",
}


def post(payload, query=""):
    req = urllib.request.Request(
        BASE + "/v1/check" + query,
        data=json.dumps(payload).encode(),
        method="POST",
        headers=H,
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:300]


print("=== LOCAL detector ===")
for k, t in SAMPLES.items():
    lang, cov = annotate_language(t)
    print(f"  {k:9s} detect={detect_language(t):8s} annotate=({lang},{cov})")

print("\n=== API /v1/check?debug=true ===")
for k, t in SAMPLES.items():
    st, j = post({"text": t}, "?debug=true")
    if isinstance(j, dict):
        sb = j.get("score_breakdown") or {}
        print(
            f"  {k:9s} {st} language={j.get('language'):6s} "
            f"label={j.get('label'):11s} fc={j.get('fact_check_source')!r} "
            f"fc_lang={'yes' if j.get('fact_check_source') else 'no'} sb_keys={sorted(sb)[:6]}"
        )
    else:
        print(f"  {k:9s} {st} {j}")
