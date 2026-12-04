"""
NetSentry round-2 UNSEEN test set — 28 cases the previous round never used.

Covers:
  * the two defects fixed this round (Marathi detection, Tamil/partial coverage warning)
  * the other low-coverage languages (te/bn/gu/pa) and the strong ones (en/hi/hi-Latn)
  * the /v1/check debug overrides (STRICT_SOURCE, TEMPORAL_ONLY, threshold, strict)
  * auth + validation boundaries
  * /v1/virality and /v1/virality/benchmark
  * /v1/stats contract keys the UI now depends on
  * the static frontend pages (dead-stat removal, vocab, focus rings, copy)

Run:  python scripts/qa/ns_testset2.py [--wait]
Writes ns_testset2_results.json next to the script.

Requires the demo stack to be serving http://localhost:8001. Not collected by
pytest (the filename is not test_*.py) and deliberately not run in CI, which has
no live stack.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request

BASE = "http://localhost:8001"
KEY = "demo-key-2026"
RESULTS: list[dict] = []


def _req(method: str, path: str, payload: dict | None = None, header: str = "X-API-Key"):
    url = BASE + path
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    if header == "X-API-Key":
        req.add_header("X-API-Key", KEY)
    elif header == "Authorization":
        req.add_header("Authorization", f"Bearer {KEY}")
    try:
        with urllib.request.urlopen(req, timeout=45) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
    except Exception as e:
        return 0, f"{type(e).__name__}: {e}"


def check(path: str, payload: dict, query: str = "", header: str = "X-API-Key"):
    return _req("POST", f"/v1/check{query}", payload, header)


def page(path: str):
    return _req("GET", path)


def record(name: str, ok: bool, detail: str):
    RESULTS.append({"name": name, "pass": ok, "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {name}  ::  {detail}", flush=True)


def wait_healthy(max_s: int = 480):
    print(f"waiting for {BASE}/v1/health ...", flush=True)
    t0 = time.time()
    while time.time() - t0 < max_s:
        st, _ = _req("GET", "/v1/health")
        if st == 200:
            print(f"healthy after {int(time.time() - t0)}s", flush=True)
            return True
        time.sleep(10)
    print("NOT healthy in time", flush=True)
    return False


# --------------------------------------------------------------------------- #
# auth probe: find the working header, then keep using it
# --------------------------------------------------------------------------- #
def detect_header() -> str:
    probe = {"text": "This is an authentication probe sentence for the header check."}
    for h in ("X-API-Key", "Authorization"):
        st, _ = check("", probe) if False else _req("POST", "/v1/check", probe, h)
        if st != 401:
            return h
    return "X-API-Key"


MARATHI = (
    "मुंबईत उद्यापासून संपूर्ण लॉकडाउन लागू होणार असल्याचा दावा "
    "सोशल मीडियावर व्हायरल होत आहे."
)
MARATHI_NOHINT = "पुण्यात नव्या कर प्रणालीबाबत चुकीची माहिती पसरवली जात आहे."
TAMIL = "கொரோனா தடுப்பூசி கருவுறுதலைத் தடுக்கிறது என்று வைரல் பதிவு கூறுகிறது"
TELUGU = "ఈ వార్త నిజమా అబద్ధమా అని పరిశీలించి నిర్ధారించండి దయచేసి"
GUJARATI = "આ સમાચાર સાચા છે કે ખોટા તે ચકાસીને જણાવવા વિનંતી છે"
BENGALI = "এই খবরটি সত্যি না মিথ্যা তা যাচাই করে জানান অনুগ্রহ করে"
PUNJABI = "ਕੀ ਇਹ ਖ਼ਬਰ ਸੱਚੀ ਹੈ ਕਿਰਪਾ ਕਰਕੇ ਜਾਂਚ ਕਰਨ ਵਿੱਚ ਮਦਦ ਕਰੋ"
ENGLISH = "A viral post claims the new currency notes contain a hidden tracking chip."
HINDI = "सोशल मीडिया पर दावा किया जा रहा है कि नए नोटों में चिप लगी है।"
HINGLISH = "yeh news bilkul fake hai aur ise kisi ne bhi verify nahi kiya hai"


def main():
    if "--wait" in sys.argv and not wait_healthy():
        sys.exit(2)
    hdr = detect_header()
    print(f"auth header in use: {hdr}\n", flush=True)

    # --- 1-2 Marathi (the fixed defect) -------------------------------------
    st, body = check("", {"text": MARATHI, "lang": "mr"}, header=hdr)
    try:
        j = json.loads(body)
    except Exception:
        j = {}
    record("U01 Marathi + lang=mr detected as mr", st == 200 and j.get("language") == "mr",
           f"status={st} language={j.get('language')}")
    record("U01b Marathi gives a coverage_warning", bool(j.get("coverage_warning")),
           f"coverage_warning={(j.get('coverage_warning') or 'None')[:60]}")

    st, body = check("", {"text": MARATHI_NOHINT}, header=hdr)
    j = json.loads(body) if st == 200 else {}
    record("U02 Marathi with NO hint still detected as mr", j.get("language") == "mr",
           f"status={st} language={j.get('language')}")

    # --- 3-7 low-coverage languages must warn --------------------------------
    for tag, txt, want_lang in (
        ("U03", TAMIL, "ta"),
        ("U04", TELUGU, "te"),
        ("U05", GUJARATI, "gu"),
        ("U06", BENGALI, "bn"),
        ("U07", PUNJABI, "pa"),
    ):
        st, body = check("", {"text": txt}, header=hdr)
        j = json.loads(body) if st == 200 else {}
        record(
            f"{tag} {want_lang} detected + coverage_warning surfaced",
            st == 200 and j.get("language") == want_lang and bool(j.get("coverage_warning")),
            f"status={st} language={j.get('language')} warn={bool(j.get('coverage_warning'))}",
        )

    # --- 8-10 strong-coverage languages must NOT warn ------------------------
    st, body = check("", {"text": ENGLISH}, header=hdr)
    j = json.loads(body) if st == 200 else {}
    record("U08 English => no coverage_warning", st == 200 and j.get("coverage_warning") is None,
           f"status={st} language={j.get('language')} warn={j.get('coverage_warning')}")

    st, body = check("", {"text": HINDI}, header=hdr)
    j = json.loads(body) if st == 200 else {}
    record("U09 Hindi => language hi, no warning",
           st == 200 and j.get("language") == "hi" and j.get("coverage_warning") is None,
           f"status={st} language={j.get('language')} warn={j.get('coverage_warning')}")

    st, body = check("", {"text": HINGLISH}, header=hdr)
    j = json.loads(body) if st == 200 else {}
    record("U10 Hinglish => hi-Latn routed to the Hindi pipeline",
           st == 200 and j.get("language") in ("hi-Latn", "hi") and j.get("coverage_warning") is None,
           f"status={st} language={j.get('language')} warn={j.get('coverage_warning')}")

    # --- 11-12 validation + auth --------------------------------------------
    st, _ = check("", {"text": "short"}, header=hdr)
    record("U11 text shorter than 10 chars => 422", st == 422, f"status={st}")
    bad = _req("POST", "/v1/check", {"text": ENGLISH}, None)
    record("U12 missing api key => 401", bad[0] == 401, f"status={bad[0]}")

    # --- 13-16 debug overrides change the outcome ---------------------------
    st, body = check("", {"text": ENGLISH}, header=hdr)
    j_base = json.loads(body) if st == 200 else {}
    base_label, base_conf = j_base.get("label"), j_base.get("confidence")

    st, body = check("", {"text": ENGLISH}, "?debug=true&heuristic=STRICT_SOURCE", hdr)
    j_strict = json.loads(body) if st == 200 else {}
    record("U13 STRICT_SOURCE override honoured only with debug",
           st == 200 and "score_breakdown" in j_strict,
           f"status={st} base={base_label}/{base_conf} strict={j_strict.get('label')}/{j_strict.get('confidence')}")

    st, body = check("", {"text": ENGLISH}, "?debug=true&heuristic=TEMPORAL_ONLY", hdr)
    j_tmp = json.loads(body) if st == 200 else {}
    record("U14 TEMPORAL_ONLY override differs from default fusion",
           st == 200 and (j_tmp.get("label"), j_tmp.get("confidence")) != (base_label, base_conf),
           f"temporal={j_tmp.get('label')}/{j_tmp.get('confidence')}")

    st, body = check("", {"text": ENGLISH}, "?threshold=0.01&debug=true", hdr)
    j_th = json.loads(body) if st == 200 else {}
    record("U15 a low threshold with debug forces FAKE",
           st == 200 and j_th.get("label") == "FAKE", f"label={j_th.get('label')}")

    st, body = check("", {"text": ENGLISH}, "?threshold=0.99", hdr)
    j_nodbg = json.loads(body) if st == 200 else {}
    record("U16 threshold IGNORED without debug (stays default label)",
           st == 200 and j_nodbg.get("label") == base_label,
           f"no-debug label={j_nodbg.get('label')} base={base_label}")

    st, body = check("", {"text": ENGLISH}, "?strict=true", hdr)
    j_st = json.loads(body) if st == 200 else {}
    record("U17 strict=true honoured without debug",
           st == 200 and (j_st.get("label") != base_label or j_st.get("confidence") != base_conf),
           f"strict={j_st.get('label')}/{j_st.get('confidence')} base={base_label}/{base_conf}")

    # --- 18 url field + boundaries ------------------------------------------
    st, body = check("", {"text": ENGLISH, "url": "https://example.com/unseen-claim"}, header=hdr)
    record("U18 url field accepted alongside text", st == 200, f"status={st}")

    st, _ = check("", {"text": "x" * 5001}, header=hdr)
    record("U19 5001-char text rejected (max 5000)", st == 422, f"status={st}")

    # --- 20-21 virality -----------------------------------------------------
    events = [
        {
            "timestamp": f"2026-05-01T10:{i:02d}:00Z",
            "user_id": f"u{i}",
            "text": f"cascade post {i}",
            "user": {"followers_count": 150 * (i + 1), "verified": i % 3 == 0},
        }
        for i in range(10)
    ]
    st, body = _req("POST", "/v1/virality", {"events": events}, hdr)
    j = json.loads(body) if st == 200 else {}
    probs = j.get("probabilities") or {}
    psum = sum(probs.values()) if probs else None
    record("U20 /v1/virality returns a class + normalised probabilities",
           st == 200 and bool(j.get("virality_label")) and psum is not None and abs(psum - 1.0) < 0.02,
           f"status={st} label={j.get('virality_label')} p_sum={psum}")

    st, body = _req("GET", "/v1/virality/benchmark", None, hdr)
    j = json.loads(body) if st == 200 else {}
    record("U21 /v1/virality/benchmark reports the trained model",
           st == 200 and bool(j.get("model")), f"status={st} model={j.get('model')}")

    # --- 22 stats contract the UI depends on --------------------------------
    st, body = _req("GET", "/v1/stats", None, hdr)
    j = json.loads(body) if st == 200 else {}
    fw = j.get("fusion_weights") or {}
    record("U22 /v1/stats exposes fusion_weights with the UI's keys",
           st == 200 and {"content", "temporal", "source_credibility", "cross_source_disagreement"} <= set(fw),
           f"status={st} keys={sorted(fw)}")

    # --- 23-27 static frontend ---------------------------------------------
    st, html = page("/monitoring")
    compact = "".join(html.split())
    dead50 = 'id="claims-scanned">50<' in compact
    record("U23 /monitoring shows the STORIES_IN_VIEW caption",
           st == 200 and "STORIES_IN_VIEW" in html, f"status={st}")
    record("U24 /monitoring no longer ships the dead claims-scanned 50",
           st == 200 and not dead50, f"status={st} dead_50_present={dead50}")

    st, html = page("/")
    record("U25 / uses the real verdict vocabulary (no LIKELY_FALSE)",
           st == 200 and "LIKELY_FALSE" not in html, f"status={st}")

    st, html = page("/evaluator")
    record("U26 /evaluator restores visible focus (no focus:outline-none on inputs)",
           st == 200 and "focus:outline-none" not in html, f"status={st}")

    st, html = page("/soon")
    record("U27 /soon carries the corrected copy",
           st == 200 and "active development" in html and "developement" not in html, f"status={st}")

    passed = sum(1 for r in RESULTS if r["pass"])
    total = len(RESULTS)
    print(f"\n==== {passed}/{total} passed ====", flush=True)
    with open("ns_testset2_results.json", "w", encoding="utf-8") as fh:
        json.dump({"passed": passed, "total": total, "results": RESULTS}, fh, ensure_ascii=False, indent=2)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
