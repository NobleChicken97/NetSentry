// Analyst review loop: fetch the top queue, record a label + confidence +
// comment, and POST it to /v1/feedback. No build step; plain browser APIs.

const $ = (id) => document.getElementById(id);

const LABELS = [
  ["FAKE", "Likely false"],
  ["REAL", "Likely true"],
  ["UNVERIFIED", "Not enough evidence"],
  ["NEEDS_MORE_EVIDENCE", "Needs more evidence"],
];

let queue = [];
let index = 0;
let selectedLabel = null;
let startedAt = 0;

function apiKey() {
  return ($("apiKey").value || "demo-key-2026").trim();
}

function headers() {
  return { "Content-Type": "application/json", "X-API-Key": apiKey() };
}

function setStatus(message) {
  $("reviewStatus").textContent = message;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function labelClass(label) {
  if (label === "FAKE") return "bg-red-100 text-red-800 border-red-800";
  if (label === "REAL") return "bg-green-100 text-green-800 border-green-800";
  return "bg-amber-100 text-amber-900 border-amber-800";
}

function renderCalibration(panel, data, title, note) {
  panel.replaceChildren();
  panel.append(el("div", "font-label-mono text-label-mono uppercase bg-primary text-on-primary px-2 py-0.5 inline-block mb-3", title));
  const grid = el("div", "grid grid-cols-2 md:grid-cols-4 gap-3");
  const metrics = [
    ["ECE", data.ece, 3],
    ["Brier", data.brier, 3],
    ["AURC", data.aurc, 3],
    ["Conformal coverage", data.conformal_coverage, 3],
    ["Mean set size", data.mean_set_size, 2],
    ["Abstain rate", data.abstain_rate, 3],
    ["Rows", data.test_rows ?? data.n, 0],
    ["Folds", data.folds, 0],
  ];
  for (const [label, value, digits] of metrics) {
    if (value === undefined || value === null) continue;
    const cell = el("div", "border-[1.5px] border-primary bg-background p-3");
    cell.append(el("div", "font-label-mono text-label-mono uppercase text-on-surface-variant", label));
    cell.append(el("div", "text-xl font-bold", Number(value).toFixed(digits)));
    grid.append(cell);
  }
  panel.append(grid);
  if (note) panel.append(el("p", "text-sm text-on-surface-variant mt-3", note));
}

async function loadCalibrationReport() {
  const panel = $("calibrationPanel");
  try {
    const response = await fetch("/v1/calibration/fusion", { headers: headers() });
    if (!response.ok) {
      panel.replaceChildren(el("p", "font-label-mono text-label-mono uppercase text-on-surface-variant", "No fusion calibration report yet. Run scripts/evaluate_fusion_calibration.py."));
      return;
    }
    const data = await response.json();
    renderCalibration(panel, data, "FUSION_CALIBRATION", "Group-held-out by story on 194 variants; the report is not a held-out newsroom benchmark.");
  } catch (error) {
    panel.replaceChildren(el("p", "text-on-surface-variant", String(error)));
  }
}

async function loadContentCalibrationReport() {
  const panel = $("contentCalibrationPanel");
  try {
    const response = await fetch("/v1/calibration/content", { headers: headers() });
    if (!response.ok) {
      panel.replaceChildren(el("p", "font-label-mono text-label-mono uppercase text-on-surface-variant", "No content calibration report yet. Run scripts/evaluate_content_calibration.py."));
      return;
    }
    const data = await response.json();
    renderCalibration(panel, data, "CONTENT_CLASSIFIER_CALIBRATION", "Held-out content-classifier split; binary scores mapped to the product classes. UNVERIFIED is structurally zero here.");
  } catch (error) {
    panel.replaceChildren(el("p", "text-on-surface-variant", String(error)));
  }
}

async function loadRetrievalReport() {
  const panel = $("retrievalPanel");
  try {
    const response = await fetch("/v1/retrieval/report", { headers: headers() });
    if (!response.ok) {
      panel.replaceChildren(el("p", "font-label-mono text-label-mono uppercase text-on-surface-variant", "No retrieval report yet. Run scripts/evaluate_retrieval.py."));
      return;
    }
    const data = await response.json();
    panel.replaceChildren();
    panel.append(el("div", "font-label-mono text-label-mono uppercase bg-primary text-on-primary px-2 py-0.5 inline-block mb-3", "RETRIEVAL_PROBE"));
    const grid = el("div", "grid grid-cols-1 md:grid-cols-2 gap-3");
    for (const [name, model] of Object.entries(data.models || {})) {
      const card = el("div", "border-[1.5px] border-primary bg-background p-3");
      card.append(el("div", "font-label-mono text-label-mono uppercase mb-2", name));
      if (model.error) {
        card.append(el("p", "text-on-surface-variant", model.error));
        grid.append(card);
        continue;
      }
      const overall = model.overall || {};
      const rows = [
        ["Recall@1", overall["recall@1"]],
        ["Recall@5", overall["recall@5"]],
        ["MRR", overall.mrr],
        ["Tamil recall@1", model.by_language?.ta?.["recall@1"]],
        ["Telugu recall@1", model.by_language?.te?.["recall@1"]],
      ];
      for (const [label, value] of rows) {
        if (value === undefined || value === null) continue;
        const row = el("div", "flex justify-between gap-3 text-sm");
        row.append(el("span", "text-on-surface-variant", label));
        row.append(el("span", "font-bold", Number(value).toFixed(3)));
        card.append(row);
      }
      grid.append(card);
    }
    panel.append(grid);
    panel.append(el("p", "text-sm text-on-surface-variant mt-3", `Probe: ${data.n_queries} queries / ${data.n_candidates} candidates. MiniLM is the shipped encoder; e5-small is a migration candidate, not a default switch.`));
  } catch (error) {
    panel.replaceChildren(el("p", "text-on-surface-variant", String(error)));
  }
}

async function loadCoverageReport() {
  const panel = $("coveragePanel");
  try {
    const response = await fetch("/v1/coverage", { headers: headers() });
    if (!response.ok) {
      panel.replaceChildren(el("p", "font-label-mono text-label-mono uppercase text-on-surface-variant", "No coverage report available."));
      return;
    }
    const data = await response.json();
    panel.replaceChildren();
    panel.append(el("div", "font-label-mono text-label-mono uppercase bg-primary text-on-primary px-2 py-0.5 inline-block mb-3", "LANGUAGE_COVERAGE"));
    const table = el("table", "w-full text-sm border-collapse");
    const head = el("thead");
    const headRow = el("tr");
    for (const title of ["Language", "Tier", "MiniLM r@1", "e5-small r@1"]) {
      headRow.append(el("th", "text-left font-label-mono text-label-mono uppercase border-b-[1.5px] border-primary px-2 py-1", title));
    }
    head.append(headRow);
    table.append(head);
    const body = el("tbody");
    const format = (value) => value === undefined || value === null ? "—" : Number(value).toFixed(3);
    for (const language of data.languages || []) {
      const row = el("tr", "border-b border-primary/20");
      row.append(el("td", "px-2 py-1 font-bold", language.code));
      row.append(el("td", "px-2 py-1", language.coverage));
      row.append(el("td", "px-2 py-1", format(language.probe?.MiniLM)));
      row.append(el("td", "px-2 py-1", format(language.probe?.["e5-small"])));
      body.append(row);
    }
    table.append(body);
    panel.append(table);
    panel.append(el("p", "text-sm text-on-surface-variant mt-3", `KB points: ${data.kb_count ?? "unavailable"} · probe recall@1 over 236 queries / 50 candidates.`));
  } catch (error) {
    panel.replaceChildren(el("p", "text-on-surface-variant", String(error)));
  }
}

async function loadStats() {
  try {
    const response = await fetch("/v1/feedback/stats", { headers: headers() });
    if (!response.ok) return;
    const data = await response.json();
    const stats = $("stats");
    stats.replaceChildren();
    const cards = [
      ["Reviewed", data.total ?? 0],
      ["Analyst FAKE", data.by_analyst_label?.FAKE ?? 0],
      ["Analyst REAL", data.by_analyst_label?.REAL ?? 0],
      ["Analyst UNVERIFIED", data.by_analyst_label?.UNVERIFIED ?? 0],
    ];
    for (const [label, value] of cards) {
      const card = el("div", "border-[1.5px] border-primary bg-background p-3");
      card.append(el("div", "font-label-mono text-label-mono uppercase text-on-surface-variant", label));
      card.append(el("div", "text-2xl font-bold", String(value)));
      stats.append(card);
    }
  } catch (error) {
    console.warn("stats unavailable", error);
  }
}

async function loadQueue() {
  setStatus("");
  $("queueStatus").textContent = "LOADING";
  try {
    const response = await fetch("/v1/review/queue?limit=20", { headers: headers() });
    if (!response.ok) {
      const body = await response.text();
      throw new Error(`Queue failed (${response.status}): ${body.slice(0, 120)}`);
    }
    const data = await response.json();
    queue = Array.isArray(data.stories) ? data.stories : [];
    index = 0;
    $("queueStatus").textContent = `${queue.length} STORIES`;
    renderCard();
    loadStats();
  } catch (error) {
    $("queueStatus").textContent = "ERROR";
    setStatus(String(error));
  }
}

function renderCard() {
  const card = $("reviewCard");
  card.replaceChildren();
  selectedLabel = null;

  if (index >= queue.length) {
    card.append(el("p", "text-on-surface-variant", queue.length ? "Queue complete. Reload to review again." : "No stories yet. Start the demo server or ingest a story, then reload."));
    return;
  }

  const story = queue[index];
  startedAt = Date.now();

  const top = el("div", "flex flex-wrap items-center gap-2 mb-3");
  top.append(el("span", `font-label-mono text-label-mono uppercase border-[1.5px] px-2 py-0.5 ${labelClass(story.label)}`, `MACHINE: ${story.label}`));
  top.append(el("span", "font-label-mono text-label-mono uppercase border-[1.5px] border-primary px-2 py-0.5", `CONF: ${Number(story.confidence ?? 0).toFixed(2)}`));
  top.append(el("span", "font-label-mono text-label-mono uppercase border-[1.5px] border-primary px-2 py-0.5", `LANG: ${story.language || "?"}`));
  top.append(el("span", "font-label-mono text-label-mono uppercase text-on-surface-variant", `${index + 1} / ${queue.length}`));
  if (story.review_reason) {
    top.append(el("span", "font-label-mono text-label-mono uppercase border-[1.5px] border-primary px-2 py-0.5", `REVIEW: ${story.review_reason}`));
  }
  card.append(top);

  card.append(el("h2", "text-xl md:text-2xl font-bold leading-snug mb-2", story.headline || "(untitled claim)"));
  if (story.explanation) card.append(el("p", "text-on-surface-variant mb-3", story.explanation));
  if (story.coverage_warning) card.append(el("p", "text-sm text-amber-900 bg-amber-50 border-l-4 border-amber-700 p-2 mb-3", story.coverage_warning));

  const sourceBox = el("div", "flex flex-wrap gap-2 mb-4");
  const sources = Array.isArray(story.sources) ? story.sources : [];
  if (!sources.length) {
    sourceBox.append(el("span", "font-label-mono text-label-mono uppercase text-on-surface-variant", "NO SOURCE EVIDENCE"));
  } else {
    for (const source of sources) {
      const name = source.source || source.name || "source";
      const tier = source.tier ?? "?";
      sourceBox.append(el("span", "font-label-mono text-label-mono uppercase border-[1.5px] border-primary px-2 py-0.5", `${name} T${tier}`));
    }
  }
  card.append(sourceBox);

  card.append(el("div", "font-label-mono text-label-mono uppercase text-on-surface-variant mb-2", "Your verdict"));
  const labelRow = el("div", "flex flex-wrap gap-2 mb-4");
  for (const [value, text] of LABELS) {
    const button = el("button", "font-label-mono text-label-mono uppercase border-[1.5px] border-primary px-3 py-2 hover:bg-primary hover:text-on-primary transition-colors", text);
    button.type = "button";
    button.dataset.label = value;
    button.addEventListener("click", () => {
      selectedLabel = value;
      for (const other of labelRow.querySelectorAll("button")) {
        other.classList.remove("bg-primary", "text-on-primary");
      }
      button.classList.add("bg-primary", "text-on-primary");
    });
    labelRow.append(button);
  }
  card.append(labelRow);

  const form = el("div", "grid grid-cols-1 md:grid-cols-3 gap-3 mb-3");
  const confidenceWrap = el("div");
  confidenceWrap.append(el("label", "font-label-mono text-label-mono uppercase text-on-surface-variant block", "Confidence (1-5)"));
  const confidence = el("select", "border-[1.5px] border-primary bg-background px-2 py-1 w-full");
  confidence.id = "confidence";
  for (const value of [1, 2, 3, 4, 5]) {
    const option = el("option", "", String(value));
    option.value = String(value);
    if (value === 4) option.selected = true;
    confidence.append(option);
  }
  confidenceWrap.append(confidence);

  const analystWrap = el("div");
  analystWrap.append(el("label", "font-label-mono text-label-mono uppercase text-on-surface-variant block", "Analyst id (optional)"));
  const analyst = el("input", "border-[1.5px] border-primary bg-background px-2 py-1 w-full");
  analyst.id = "analystId";
  analyst.type = "text";
  analyst.placeholder = "e.g. reviewer-1";
  analystWrap.append(analyst);

  const timeWrap = el("div");
  timeWrap.append(el("span", "font-label-mono text-label-mono uppercase text-on-surface-variant block", "Time on this claim"));
  timeWrap.append(el("span", "font-label-mono text-label-mono uppercase text-primary", "tracked automatically"));
  form.append(confidenceWrap, analystWrap, timeWrap);
  card.append(form);

  const commentWrap = el("div", "mb-3");
  commentWrap.append(el("label", "font-label-mono text-label-mono uppercase text-on-surface-variant block", "Comment (optional)"));
  const comment = el("textarea", "border-[1.5px] border-primary bg-background px-2 py-1 w-full", "");
  comment.id = "comment";
  comment.rows = 3;
  comment.maxLength = 2000;
  comment.placeholder = "What evidence changed your decision?";
  commentWrap.append(comment);
  card.append(commentWrap);

  const actions = el("div", "flex flex-wrap items-center gap-3");
  const save = el("button", "font-label-mono text-label-mono uppercase bg-primary text-on-primary border-[1.5px] border-primary px-4 py-2 hover:bg-background hover:text-primary transition-colors", "Save feedback");
  save.type = "button";
  save.addEventListener("click", saveFeedback);
  actions.append(save);
  actions.append(el("span", "font-label-mono text-label-mono uppercase text-on-surface-variant", "POST /v1/feedback"));
  card.append(actions);
}

async function exportFeedback() {
  try {
    const response = await fetch("/v1/feedback/export?limit=1000", { headers: headers() });
    if (!response.ok) throw new Error(`Export failed (${response.status})`);
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "netsentry_feedback.json";
    document.body.append(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
    setStatus("Exported feedback JSON.");
  } catch (error) {
    setStatus(String(error));
  }
}

async function saveFeedback() {
  if (index >= queue.length) return;
  if (!selectedLabel) {
    setStatus("Choose a verdict before saving.");
    return;
  }
  const story = queue[index];
  const seconds = Math.max(1, Math.round((Date.now() - startedAt) / 1000));
  const payload = {
    claim_id: String(story.id || `story-${index}`).slice(0, 64),
    headline: String(story.headline || "").slice(0, 500),
    machine_label: story.label,
    analyst_label: selectedLabel,
    confidence: Number($("confidence").value),
    language: story.language || null,
    evidence_opened: [],
    seconds,
    comment: ($("comment").value || "").trim().slice(0, 2000) || null,
    analyst_id: ($("analystId").value || "").trim().slice(0, 64) || null,
  };
  try {
    const response = await fetch("/v1/feedback", {
      method: "POST",
      headers: headers(),
      body: JSON.stringify(payload),
    });
    if (!response.ok) {
      const body = await response.text();
      throw new Error(`Save failed (${response.status}): ${body.slice(0, 160)}`);
    }
    setStatus(`Saved ${selectedLabel} for ${payload.claim_id}.`);
    index += 1;
    renderCard();
    loadStats();
  } catch (error) {
    setStatus(String(error));
  }
}

$("loadQueue").addEventListener("click", loadQueue);
$("exportFeedback").addEventListener("click", exportFeedback);
loadCalibrationReport();
loadContentCalibrationReport();
loadRetrievalReport();
loadCoverageReport();
loadStats();
