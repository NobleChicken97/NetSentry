import { DEFAULT_SETTINGS, checkClaim, validateClaim, verdictView } from "./lib/api.js";

const $ = id => document.getElementById(id);
const resultEl = $("result");

function show(tone, title, body, extra = []) {
  resultEl.hidden = false;
  resultEl.className = `tone-${tone}`;
  resultEl.replaceChildren();
  const h = document.createElement("h2");
  h.textContent = title;
  resultEl.append(h);
  if (body) {
    const p = document.createElement("p");
    p.textContent = body;
    resultEl.append(p);
  }
  extra.forEach(node => resultEl.append(node));
}

async function prefillFromSelection() {
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab?.id || !/^https?:/.test(tab.url ?? "")) return;
    const [{ result }] = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: () => String(getSelection() ?? ""),
    });
    if (result && result.trim()) $("claim").value = result.trim();
  } catch { /* restricted page (chrome://, store) — leave the box empty */ }
}

$("check").addEventListener("click", async () => {
  const checked = validateClaim($("claim").value);
  if (!checked.ok) return show("error", "Too short", checked.error);

  $("check").disabled = true;
  show("loading", "Checking…");
  try {
    const stored = await chrome.storage.sync.get(DEFAULT_SETTINGS);
    const v = verdictView(await checkClaim({ ...DEFAULT_SETTINGS, ...stored }, checked.claim));
    const extra = [];
    if (v.warning) {
      const w = document.createElement("p");
      w.className = "warn";
      w.textContent = v.warning;
      extra.push(w);
    }
    if (v.factCheck) {
      const a = document.createElement("a");
      a.href = v.factCheck.url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.textContent = v.factCheck.title;
      extra.push(a);
    }
    show(v.tone, `${v.label} · ${v.confidencePct}%`, v.explanation, extra);
  } catch (error) {
    show("error", "Check failed", error.message);
  } finally {
    $("check").disabled = false;
  }
});

$("open-options").addEventListener("click", e => {
  e.preventDefault();
  chrome.runtime.openOptionsPage();
});

prefillFromSelection();
