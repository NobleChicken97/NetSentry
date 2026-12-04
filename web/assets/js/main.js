(() => {
  "use strict";

  const DEMO_HOSTS = new Set([
    "localhost",
    "127.0.0.1",
    "::1",
    "netsentry.noblechicken.me",
  ]);
  const DEFAULT_DEMO_KEY = "demo-key-2026";

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

  const escapeHtml = (value) => String(value ?? "").replace(/[&<>'"]/g, (character) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", "\"": "&quot;"
  }[character]));

  const fmtNum = (value, digits = 2) => (value === null || value === undefined || Number.isNaN(Number(value)) ? "—" : Number(value).toFixed(digits));

  const timestampFormatter = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

  const apiKey = () => {
    const configuredKey = window.localStorage.getItem("netsentry-api-key");
    if (configuredKey) return configuredKey;
    return DEMO_HOSTS.has(window.location.hostname) ? DEFAULT_DEMO_KEY : null;
  };

  async function request(path, options = {}) {
    const headers = new Headers(options.headers || {});
    const key = apiKey();
    if (key) headers.set("X-API-Key", key);
    if (options.body && !headers.has("Content-Type")) headers.set("Content-Type", "application/json");

    const response = await fetch(path, { ...options, headers });
    const isJson = response.headers.get("content-type")?.includes("application/json");
    const payload = isJson ? await response.json() : null;
    if (!response.ok) {
      const detail = payload?.detail || `Request failed (${response.status}).`;
      if (response.status === 401 && !key) {
        throw new Error("API authentication is required. Set a localStorage netsentry-api-key before using this hosted demo.");
      }
      throw new Error(detail);
    }
    return payload;
  }

  function setBusy(button, busy, idleText, busyText = "ANALYZING…") {
    if (!button) return;
    button.disabled = busy;
    const label = $("span[id$='btn-text']", button) || $("#check-btn-text, #deep-scan-btn-text, #inject-btn-text", button) || button;
    if (label.dataset.label === undefined) label.dataset.label = label.textContent;
    label.textContent = busy ? busyText : (label.dataset.label ?? idleText);
  }

  function verdictClass(label) {
    return ["FAKE", "REAL", "UNVERIFIED"].includes(label) ? label : "UNVERIFIED";
  }

  function renderVerdict(result) {
    const label = verdictClass(result.label);
    const confidence = Math.round(Number(result.confidence || 0) * 100);
    const warning = result.coverage_warning
      ? `<p class="font-label-mono text-label-mono mt-4 border-l-4 border-secondary-container pl-3">${escapeHtml(result.coverage_warning)}</p>`
      : "";
    const source = result.fact_check_source ? escapeHtml(result.fact_check_source) : "No direct fact-check match";
    return `<article class="netsentry-result" data-verdict="${label}">
      <span class="netsentry-result__label">${label}</span>
      <h2 class="netsentry-result__headline">${escapeHtml(result.headline)}</h2>
      <p class="font-body-md text-body-md">${escapeHtml(result.explanation)}</p>
      ${warning}
      <dl class="netsentry-result__meta">
        <div><dt>CONFIDENCE</dt><dd>${confidence}%</dd></div>
        <div><dt>LANGUAGE</dt><dd>${escapeHtml(result.language || "—")}</dd></div>
        <div><dt>FACT_CHECK</dt><dd>${source}</dd></div>
      </dl>
    </article>`;
  }

  function renderError(message) {
    return `<p class="netsentry-error" role="alert">${escapeHtml(message)}</p>`;
  }

  function initMobileNav() {
    const button = $("#menu-btn");
    const nav = $("#mobile-nav");
    if (!button || !nav) return;
    button.setAttribute("aria-expanded", "false");
    button.addEventListener("click", () => {
      const open = nav.classList.toggle("hidden") === false;
      nav.classList.toggle("flex", open);
      button.setAttribute("aria-expanded", String(open));
    });
  }

  async function updateHealthStatus() {
    const statusText = $("#api-status-text");
    const feedStatus = $("#feed-status");
    try {
      const health = await request("/v1/health");
      const operational = health.status === "ok";
      if (statusText) statusText.textContent = operational ? "SYS_OK" : "DEGRADED";
      if (feedStatus) feedStatus.textContent = operational ? "SYSTEMS_OPERATIONAL" : "DEGRADED";
    } catch {
      if (statusText) statusText.textContent = "OFFLINE";
      if (feedStatus) feedStatus.textContent = "DEGRADED";
    }
  }

  function initHome() {
    const input = $("#claim-input");
    const language = $("#claim-lang");
    const button = $("#check-btn");
    const resultSection = $("#result-section");
    const resultContainer = $("#result-container");
    if (!input || !button || !resultSection || !resultContainer) return;

    const submit = async () => {
      const text = input.value.trim();
      if (text.length < 10) {
        resultSection.classList.remove("hidden");
        resultContainer.innerHTML = renderError("Enter at least 10 characters before verification.");
        return;
      }
      setBusy(button, true, "VERIFY NOW");
      resultSection.classList.remove("hidden");
      resultContainer.innerHTML = "<p class='font-label-mono text-label-mono uppercase'>VERIFYING_CLAIM…</p>";
      try {
        const result = await request("/v1/check", {
          method: "POST",
          body: JSON.stringify({ text, lang: language?.value || "en" })
        });
        resultContainer.innerHTML = renderVerdict(result);
        resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
      } catch (error) {
        resultContainer.innerHTML = renderError(error.message);
      } finally {
        setBusy(button, false, "VERIFY NOW");
      }
    };

    button.addEventListener("click", submit);
    input.addEventListener("keydown", (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") submit();
    });

    $("#fab-search")?.addEventListener("click", () => input.focus());
    void loadRecentStories();
  }

  async function loadRecentStories() {
    const container = $("#recent-list");
    if (!container) return;
    const emptyState = `<p class="p-8 text-center font-label-mono text-label-mono uppercase text-on-surface-variant">NO_PROCESSED_STORIES_YET</p>`;
    try {
      const data = await request("/v1/stories/top?n=3");
      if (!data.stories?.length) {
        container.innerHTML = emptyState;
        return;
      }
      container.innerHTML = data.stories.map((story) => `<a href="/evaluator" class="group hover:bg-primary hover:text-on-primary transition-colors duration-300 flex flex-col min-h-56 p-6 border-primary">
        <div class="flex justify-between gap-4 mb-6"><span class="font-label-mono text-label-mono border border-primary px-2 py-1" data-verdict="${verdictClass(story.label)}">${escapeHtml(story.label)}</span><span class="font-label-mono text-label-mono">${Math.round(Number(story.confidence || 0) * 100)}%</span></div>
        <h3 class="font-headline-lg-mobile text-headline-lg-mobile md:text-[32px] leading-tight uppercase">${escapeHtml(story.headline)}</h3>
      </a>`).join("");
    } catch {
      container.innerHTML = emptyState;
    }
  }

  function initEvaluator() {
    const button = $("#inject-btn");
    const target = $("#inject-target");
    const heuristic = $("#inject-heuristic");
    const threshold = $("#inject-threshold");
    if (button && target) {
      button.addEventListener("click", async () => {
        const text = target.value.trim();
        if (text.length < 10) {
          target.setCustomValidity("Enter a claim with at least 10 characters.");
          target.reportValidity();
          target.setCustomValidity("");
          return;
        }
        const params = new URLSearchParams({ debug: "true" });
        if (heuristic?.value && heuristic.value !== "DEFAULT_FUSION") params.set("heuristic", heuristic.value);
        if (threshold?.value) params.set("threshold", threshold.value);
        setBusy(button, true, "EXECUTE_INJECTION");
        try {
          const result = await request(`/v1/check?${params}`, { method: "POST", body: JSON.stringify({ text }) });
          appendExecution(result);
        } catch (error) {
          appendExecution(null, error.message);
        } finally {
          setBusy(button, false, "EXECUTE_INJECTION");
        }
      });
    }
    $("#live-status-btn")?.addEventListener("click", () => void updateHealthStatus());
    void loadEvaluatorStats();
    void loadExecutionLog();
    void loadViralityBenchmark();
    initViralityDemo();
    initIngestDemo();
  }

  // -------------------------------------------------------------------------
  // Live ingestion timeline demo (deterministic replay over the real pipeline)
  // -------------------------------------------------------------------------
  function initIngestDemo() {
    const scenarioSelect = $("#ingest-scenario");
    const loadBtn = $("#ingest-load-btn");
    const stepBtn = $("#ingest-step-btn");
    const playBtn = $("#ingest-play-btn");
    const resetBtn = $("#ingest-reset-btn");
    const status = $("#ingest-status");
    const timeline = $("#ingest-timeline");
    const graph = $("#ingest-graph");
    const featureRows = $("#ingest-feature-rows");
    const formula = $("#ingest-formula");
    const matchLine = $("#ingest-match");
    const pipelineRail = $("#ingest-pipeline");
    const chart = $("#ingest-chart");
    const actorsPanel = $("#ingest-actors");
    const actorBadge = $("#ingest-actor-badge");
    const itemsPanel = $("#ingest-items");
    const itemCount = $("#ingest-item-count");
    const kpi = {
      steps: $("#kpi-steps"),
      sources: $("#kpi-sources"),
      nodes: $("#kpi-nodes"),
      cascade: $("#kpi-cascade"),
      cib: $("#kpi-cib"),
      verdict: $("#kpi-verdict")
    };
    if (!scenarioSelect || !loadBtn) return;

    const BASE_FORMULA = [
      "tgnn = 0.35*rate + 0.40*cascade + 0.25*depth",
      "virality = 0.45*rate + 0.35*cascade + 0.20*depth"
    ].join("\n");
    const STAGE_ORDER = ["INGEST", "LANGUAGE", "EMBED", "CLUSTER", "SCORERS", "FUSION", "OVERRIDES", "VERDICT"];

    let scenarios = null;
    let stepIndex = 0;
    let playing = false;
    let busy = false;
    let history = [];

    const setStatus = (text) => { if (status) status.textContent = text; };

    const resetPanels = () => {
      history = [];
      if (timeline) timeline.innerHTML = '<p class="font-label-mono text-label-mono text-on-surface-variant uppercase">NO_INGESTED_STEPS_YET</p>';
      if (graph) graph.innerHTML = '<span class="font-label-mono text-label-mono text-on-surface-variant uppercase">GRAPH_WAITING_FOR_FIRST_INGEST</span>';
      if (featureRows) featureRows.textContent = "WAITING";
      if (formula) formula.textContent = BASE_FORMULA;
      if (matchLine) matchLine.textContent = "MINILM MATCH: —";
      if (pipelineRail) pipelineRail.innerHTML = '<div class="bg-background p-3 font-label-mono text-label-mono text-on-surface-variant uppercase">WAITING_FOR_INGEST</div>';
      if (chart) chart.innerHTML = '<p class="font-label-mono text-label-mono text-on-surface-variant uppercase">NO_STEPS_YET</p>';
      if (actorsPanel) actorsPanel.textContent = "NO_CIB_CLUSTER";
      if (actorBadge) actorBadge.textContent = "NO SIGNAL";
      if (itemsPanel) itemsPanel.textContent = "WAITING";
      if (itemCount) itemCount.textContent = "0";
      if (kpi.steps) kpi.steps.textContent = "0";
      if (kpi.sources) kpi.sources.textContent = "0";
      if (kpi.nodes) kpi.nodes.textContent = "0";
      if (kpi.cascade) kpi.cascade.textContent = "0";
      if (kpi.cib) kpi.cib.textContent = "OFF";
      if (kpi.verdict) {
        kpi.verdict.textContent = "—";
        kpi.verdict.dataset.verdict = "UNVERIFIED";
      }
    };

    async function ensureScenario() {
      if (!scenarios) {
        const data = await request("/v1/ingest/scenario");
        scenarios = data.scenarios || {};
      }
      return scenarios[scenarioSelect.value] || [];
    }

    async function runStep() {
      // Serialise ingests: a concurrent step can miss the previous step's
      // freshly-written cluster centroid and create a spurious new cluster.
      if (busy) return true;
      busy = true;
      try {
        const events = await ensureScenario();
        if (stepIndex >= events.length) {
          setStatus("SCENARIO COMPLETE // PRESS RESET TO REPLAY");
          return false;
        }
        const payload = events[stepIndex];
        const displayStep = stepIndex + 1;
        setStatus(`INGESTING STEP ${displayStep}/${events.length}…`);
        const result = await request("/v1/ingest", { method: "POST", body: JSON.stringify(payload) });
        // Advance only after success, so a failed request retries the same event.
        stepIndex += 1;
        renderIngestStep(result);
        return true;
      } finally {
        busy = false;
      }
    }

    loadBtn.addEventListener("click", async () => {
      if (busy || playing) return;
      try {
        setStatus("LOADING SCENARIO…");
        scenarios = null;
        const data = await request("/v1/ingest/scenario");
        scenarios = data.scenarios || {};
        await request("/v1/ingest/reset", { method: "POST" });
        stepIndex = 0;
        resetPanels();
        const total = (scenarios[scenarioSelect.value] || []).length;
        setStatus(`SCENARIO ${scenarioSelect.value.toUpperCase()} // ${total} STEPS // CLUSTERS NOT RESET (RESTART FOR PRISTINE)`);
      } catch (error) {
        setStatus(`ERROR: ${error.message}`);
      }
    });

    stepBtn.addEventListener("click", async () => {
      if (playing) return;
      try {
        await runStep();
      } catch (error) {
        setStatus(`ERROR: ${error.message}`);
      }
    });

    playBtn.addEventListener("click", async () => {
      if (busy && !playing) return;
      if (playing) {
        playing = false;
        playBtn.textContent = "AUTO-PLAY";
        return;
      }
      playing = true;
      playBtn.textContent = "STOP";
      try {
        while (playing) {
          const more = await runStep();
          if (!more) break;
          await new Promise((resolve) => setTimeout(resolve, 2400));
        }
      } catch (error) {
        setStatus(`ERROR: ${error.message}`);
      } finally {
        playing = false;
        playBtn.textContent = "AUTO-PLAY";
      }
    });

    resetBtn.addEventListener("click", async () => {
      if (busy) {
        playing = false;
        setStatus("STOPPING… PRESS RESET AGAIN");
        return;
      }
      try {
        playing = false;
        await request("/v1/ingest/reset", { method: "POST" });
        stepIndex = 0;
        resetPanels();
        setStatus("TIMELINE CLEARED // IN-PROCESS CLUSTERS UNCHANGED");
      } catch (error) {
        setStatus(`ERROR: ${error.message}`);
      }
    });

    function renderIngestStep(result) {
      const event = result.event || {};
      const verdict = result.verdict || {};
      const graphData = result.graph || {};
      history.push({
        step: event.step,
        final_score: event.final_score,
        tgnn_score: event.tgnn_score,
        virality_score: event.virality_score
      });
      if (timeline) {
        const empty = timeline.querySelector("p");
        if (empty) timeline.innerHTML = "";
        const gates = (event.gates || [])
          .map((gate) => `<span class="border border-secondary-container text-secondary-container px-1">${escapeHtml(gate)}</span>`)
          .join(" ");
        const row = document.createElement("article");
        row.className = "border-b-[1.5px] border-primary pb-2 flex flex-col gap-1 font-label-mono text-label-mono";
        row.innerHTML = `
          <div class="flex justify-between gap-2">
            <span>STEP ${escapeHtml(event.step)} // ${escapeHtml(event.source_name)} (T${escapeHtml(event.source_tier)})</span>
            <span data-verdict="${verdictClass(verdict.label)}">${escapeHtml(verdict.label)}</span>
          </div>
          <div class="text-on-surface-variant">conf ${Math.round(Number(verdict.confidence || 0) * 100)}% // final ${fmtNum(event.final_score, 3)} // src ${fmtNum(event.source_score, 3)} // cross ${fmtNum(event.cross_source_score, 3)}</div>
          <div class="text-on-surface-variant">tgnn ${fmtNum(event.tgnn_score, 3)} // virality ${fmtNum(event.virality_score, 3)} // nodes ${escapeHtml(event.node_count)} edges ${escapeHtml(event.edge_count)} // actors ${escapeHtml(event.actor_cluster_size || 0)}</div>
          <div class="flex flex-wrap gap-1">${gates || '<span class="text-on-surface-variant uppercase">no gate fired</span>'}</div>
        `;
        timeline.appendChild(row);
        timeline.scrollTop = timeline.scrollHeight;
      }
      if (matchLine) {
        const joined = event.matched_existing_cluster ? "JOINED EXISTING CLUSTER" : "NEW CLUSTER";
        matchLine.textContent = `MINILM MATCH: cosine ${fmtNum(event.match_similarity, 3)} // ${joined} // cluster ${event.cluster_id || "—"}`;
      }
      renderPipeline(result.stages || event.stages || []);
      renderIngestGraph(graphData);
      renderIngestFeatures(graphData);
      renderChart(history);
      updateKpis(result, history.length);
      renderActors(result.actors);
      renderItems(result.items);
      setStatus(`STEP ${event.step} DONE // ${verdict.label} (${Math.round(Number(verdict.confidence || 0) * 100)}%)`);
    }

    function renderPipeline(stages) {
      if (!pipelineRail) return;
      const list = STAGE_ORDER.map((id) => (stages || []).find((stage) => stage.id === id)).filter(Boolean);
      if (!list.length) {
        pipelineRail.innerHTML = '<div class="bg-background p-3 font-label-mono text-label-mono text-on-surface-variant uppercase">WAITING_FOR_INGEST</div>';
        return;
      }
      pipelineRail.innerHTML = list.map((stage, index) => `
        <div class="bg-background p-3 flex flex-col gap-1 border-l-[3px] ${stage.status === "fired" ? "border-secondary-container" : "border-bg-sage"}">
          <div class="flex justify-between gap-2">
            <span class="text-primary font-bold">${String(index + 1).padStart(2, "0")} ${escapeHtml(stage.label)}</span>
            <span class="${stage.status === "fired" ? "text-secondary-container" : "text-primary"} uppercase">${escapeHtml(stage.status)}</span>
          </div>
          <div class="text-on-surface-variant break-words">${escapeHtml(stage.detail)}</div>
        </div>`).join("");
    }

    function updateKpis(result, stepCount) {
      const items = result.items || [];
      const graphData = result.graph || {};
      const features = graphData.features || {};
      const actors = result.actors || {};
      const verdict = result.verdict || {};
      const uniqueSources = new Set(items.map((item) => item.source_key));
      if (kpi.steps) kpi.steps.textContent = String(stepCount);
      if (kpi.sources) kpi.sources.textContent = String(uniqueSources.size || (verdict.sources || []).length);
      if (kpi.nodes) kpi.nodes.textContent = fmtNum(features.node_count, 0);
      if (kpi.cascade) kpi.cascade.textContent = fmtNum(features.cascade_size, 0);
      if (kpi.cib) kpi.cib.textContent = actors.cib_detected ? "ON" : "OFF";
      if (kpi.verdict) {
        kpi.verdict.textContent = verdict.label || "—";
        kpi.verdict.dataset.verdict = verdictClass(verdict.label);
      }
    }

    function renderChart(points) {
      if (!chart) return;
      if (!points.length) {
        chart.innerHTML = '<p class="font-label-mono text-label-mono text-on-surface-variant uppercase">NO_STEPS_YET</p>';
        return;
      }
      const width = 340;
      const height = 140;
      const pad = 24;
      const x = (index) => (points.length === 1
        ? pad + (width - 2 * pad) / 2
        : pad + index * (width - 2 * pad) / (points.length - 1));
      const y = (value) => height - pad - Math.max(0, Math.min(1, Number(value) || 0)) * (height - 2 * pad);
      const series = [
        { key: "final_score", color: "#1f2937", label: "FINAL" },
        { key: "tgnn_score", color: "#7c8f6b", label: "HEURISTIC" },
        { key: "virality_score", color: "#b08d57", label: "VIRALITY" }
      ];
      const lines = series.map((entry) => {
        const pointsAttr = points.map((point, index) => `${x(index)},${y(point[entry.key])}`).join(" ");
        return `<polyline fill="none" stroke="${entry.color}" stroke-width="2" points="${pointsAttr}" />`;
      }).join("");
      const dots = series.map((entry) => points.map((point, index) => (
        `<circle cx="${x(index)}" cy="${y(point[entry.key])}" r="2.5" fill="${entry.color}" />`
      )).join("")).join("");
      const legend = series.map((entry) => (
        `<span class="flex items-center gap-1"><span style="display:inline-block;width:10px;height:2px;background:${entry.color}"></span>${entry.label}</span>`
      )).join("");
      chart.innerHTML = `<svg viewBox="0 0 ${width} ${height}" class="w-full h-auto" role="img" aria-label="Score evolution across ${points.length} steps">
        <line x1="${pad}" y1="${height - pad}" x2="${width - pad}" y2="${height - pad}" stroke="#9ca3af" stroke-width="1" />
        <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${height - pad}" stroke="#9ca3af" stroke-width="1" />
        <text x="4" y="${pad + 4}" font-size="8" fill="#6b7280">1.0</text>
        <text x="4" y="${height - pad}" font-size="8" fill="#6b7280">0.0</text>
        ${lines}${dots}
      </svg>
      <div class="flex gap-4 pt-1 font-label-mono text-label-mono text-on-surface-variant uppercase">${legend}</div>`;
    }

    function renderIngestGraph(graphData) {
      if (!graph) return;
      const tweets = (graphData.nodes || []).filter((node) => node.type === "tweet");
      const replyEdges = (graphData.edges || []).filter((edge) => edge.edge_type === "reply");
      if (!tweets.length) {
        graph.innerHTML = '<span class="font-label-mono text-label-mono text-on-surface-variant uppercase">NO_GRAPH_FOR_THIS_STEP</span>';
        return;
      }
      const children = new Map();
      replyEdges.forEach((edge) => {
        if (!children.has(edge.src)) children.set(edge.src, []);
        children.get(edge.src).push(edge.dst);
      });
      const source = tweets.find((node) => node.kind === "source") || tweets[0];
      const depth = new Map([[source.node_id, 0]]);
      const queue = [source.node_id];
      while (queue.length) {
        const current = queue.shift();
        (children.get(current) || []).forEach((child) => {
          if (!depth.has(child)) {
            depth.set(child, (depth.get(current) || 0) + 1);
            queue.push(child);
          }
        });
      }
      const groups = new Map();
      tweets.forEach((node) => {
        const nodeDepth = depth.get(node.node_id) ?? 1;
        if (!groups.has(nodeDepth)) groups.set(nodeDepth, []);
        groups.get(nodeDepth).push(node);
      });
      const width = 360;
      const height = 320;
      const cx = width / 2;
      const cy = height / 2;
      const positions = new Map([[source.node_id, { x: cx, y: cy }]]);
      const rings = [];
      groups.forEach((nodes, nodeDepth) => {
        if (nodeDepth === 0) return;
        const radius = Math.min(38 + nodeDepth * 44, 145);
        rings.push(`<circle cx="${cx}" cy="${cy}" r="${radius}" fill="none" stroke="#9ca3af" stroke-dasharray="2 4" stroke-width="0.8" /><text x="${cx + radius + 3}" y="${cy - 4}" font-size="7" fill="#6b7280">D${nodeDepth}</text>`);
        nodes.forEach((node, index) => {
          const angle = (2 * Math.PI * index / nodes.length) - Math.PI / 2 + nodeDepth * 0.35;
          positions.set(node.node_id, { x: cx + radius * Math.cos(angle), y: cy + radius * Math.sin(angle) });
        });
      });
      const lines = replyEdges.map((edge) => {
        const from = positions.get(edge.src);
        const to = positions.get(edge.dst);
        if (!from || !to) return "";
        return `<line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" stroke="#6b7280" stroke-width="1" opacity="0.45" />`;
      }).join("");
      const dense = tweets.length > 40;
      const circles = tweets.map((node) => {
        const point = positions.get(node.node_id);
        if (!point) return "";
        const nodeDepth = depth.get(node.node_id) ?? 1;
        const isSource = node.node_id === source.node_id;
        const radius = isSource ? 8 : (dense ? 3 : (nodeDepth === 1 ? 5 : 4));
        const fill = isSource ? "#1f2937" : (nodeDepth === 1 ? "#c7d2c0" : "#d9c8a8");
        return `<circle cx="${point.x}" cy="${point.y}" r="${radius}" fill="${fill}" stroke="#1f2937" stroke-width="1"><title>${escapeHtml(node.text || node.node_id)} (depth ${nodeDepth})</title></circle>`;
      }).join("");
      graph.innerHTML = `<svg viewBox="0 0 ${width} ${height}" class="w-full h-auto" role="img" aria-label="Radial temporal cascade graph with ${tweets.length} tweets">${rings}${lines}${circles}</svg>`;
    }

    function renderIngestFeatures(graphData) {
      const features = graphData.features || {};
      const normalized = graphData.normalized || {};
      const scores = graphData.scores || {};
      if (featureRows) {
        const keys = ["node_count", "user_count", "tweet_count", "edge_authored", "edge_reply", "edge_reply_user", "edge_mention", "cascade_size", "depth", "span_seconds"];
        featureRows.innerHTML = keys.map((key) => `
          <div class="flex justify-between gap-2 border-b border-primary/30 py-1">
            <span>${escapeHtml(key)}</span>
            <span class="text-primary">${fmtNum(features[key], key === "span_seconds" ? 1 : 0)}</span>
          </div>`).join("");
      }
      if (formula) {
        formula.textContent = [
          `rate=${fmtNum(normalized.rate, 3)} cascade=${fmtNum(normalized.cascade, 3)} depth=${fmtNum(normalized.depth, 3)}`,
          "tgnn = 0.35*rate + 0.40*cascade + 0.25*depth",
          `     = 0.35*${fmtNum(normalized.rate, 3)} + 0.40*${fmtNum(normalized.cascade, 3)} + 0.25*${fmtNum(normalized.depth, 3)} = ${fmtNum(scores.tgnn_score, 3)}`,
          "virality = 0.45*rate + 0.35*cascade + 0.20*depth",
          `         = 0.45*${fmtNum(normalized.rate, 3)} + 0.35*${fmtNum(normalized.cascade, 3)} + 0.20*${fmtNum(normalized.depth, 3)} = ${fmtNum(scores.virality_score, 3)}`
        ].join("\n");
      }
    }

    function renderActors(actors) {
      const top = actors && actors.top;
      if (actorBadge) actorBadge.textContent = actors && actors.cib_detected ? "CIB DETECTED" : "NO SIGNAL";
      if (!actorsPanel) return;
      if (!top) {
        actorsPanel.textContent = "NO_CIB_CLUSTER";
        return;
      }
      const members = (top.members || []).slice(0, 8)
        .map((member) => `<span class="border border-primary px-1">${escapeHtml(member)}</span>`)
        .join(" ");
      actorsPanel.innerHTML = `<div class="flex flex-col gap-2">
        <div class="flex justify-between"><span>${escapeHtml(top.cluster_id)}</span><span>${escapeHtml(top.size)} MEMBERS</span></div>
        <div>avg_similarity ${fmtNum(top.avg_similarity, 3)} // suspicion ${fmtNum(top.suspicion_score, 3)} // edges ${escapeHtml(top.edge_count)}</div>
        <div class="flex flex-wrap gap-1">${members}</div>
      </div>`;
    }

    function renderItems(items) {
      const rows = (items || []).slice().sort((left, right) => String(left.published_at).localeCompare(String(right.published_at)));
      if (itemCount) itemCount.textContent = String(rows.length);
      if (!itemsPanel) return;
      if (!rows.length) {
        itemsPanel.textContent = "WAITING";
        return;
      }
      itemsPanel.innerHTML = rows.map((item) => `
        <div class="grid grid-cols-[1fr_auto] gap-2 border-b border-primary/30 py-1">
          <span class="text-primary">${escapeHtml(item.source_name)} <span class="text-on-surface-variant">T${escapeHtml(item.source_tier)}</span></span>
          <span>${escapeHtml(String(item.label || "—").toUpperCase())} · c${fmtNum(item.source_credibility, 2)} · x${escapeHtml(item.spread_count)}</span>
        </div>`).join("");
    }
  }
  async function loadViralityBenchmark() {
    const container = $("#virality-benchmark-rows");
    if (!container) return;
    try {
      const data = await request("/v1/virality/benchmark");
      const summary = data.summary || {};
      const centroid = summary.centroid || [];
      const logistic = summary.logistic || [];
      const merged = new Map();
      centroid.forEach((row) => merged.set(`${row.window_type}|${row.window_value}`, { row }));
      logistic.forEach((row) => {
        const key = `${row.window_type}|${row.window_value}`;
        const entry = merged.get(key) || { row };
        entry.logistic = row;
        merged.set(key, entry);
      });
      const rows = Array.from(merged.values()).sort((a, b) => {
        if (a.row.window_type !== b.row.window_type) return a.row.window_type.localeCompare(b.row.window_type);
        return a.row.window_value - b.row.window_value;
      });
      if (!rows.length) {
        container.innerHTML = `<p class="p-4 text-center font-label-mono text-label-mono text-on-surface-variant uppercase">NO_BENCHMARK_AVAILABLE</p>`;
        return;
      }
      container.innerHTML = rows
        .map(({ row, logistic: lg }) => {
          const c = fmtNum(row.macro_f1);
          const l = lg ? fmtNum(lg.macro_f1) : "—";
          return `<div class="grid grid-cols-3 px-4 py-2 border-b-[1.5px] border-primary last:border-b-0">
            <span class="font-label-mono text-label-mono text-primary">${escapeHtml(row.window_type)}=${escapeHtml(row.window_value)}</span>
            <span class="font-label-mono text-label-mono text-on-surface-variant text-right">${c}</span>
            <span class="font-label-mono text-label-mono text-primary font-bold text-right">${l}</span>
          </div>`;
        })
        .join("");
      const overall = data.overall_mean_macro_f1 || {};
      const overallEl = $("#virality-overall");
      if (overallEl && overall.logistic != null) {
        overallEl.textContent = `${fmtNum(overall.logistic, 4)} (centroid ${fmtNum(overall.centroid, 4)})`;
      }
      const noteEl = $("#virality-model-note");
      if (noteEl && data.model) {
        const windows = (data.model.windows || []).map(([t, v]) => `${t}=${v}`).join(", ");
        noteEl.textContent = windows ? ` · served: ${windows}` : "";
      }
    } catch (error) {
      container.innerHTML = `<p class="p-4 text-center font-label-mono text-label-mono text-error uppercase">${escapeHtml(error.message)}</p>`;
    }
  }

  const VIRALITY_SAMPLE = [
    { timestamp: "2026-01-01T00:00:00Z", user_id: "u_root", tweet_id: "t1", kind: "source", text: "Breaking: claim circulating" },
    { timestamp: "2026-01-01T00:05:00Z", user_id: "u_a", tweet_id: "t2", kind: "reply", in_reply_to_tweet_id: "t1", text: "Is this true?" },
    { timestamp: "2026-01-01T00:11:00Z", user_id: "u_b", tweet_id: "t3", kind: "reply", in_reply_to_tweet_id: "t1", text: "Sharing widely" },
    { timestamp: "2026-01-01T00:19:00Z", user_id: "u_c", tweet_id: "t4", kind: "reply", in_reply_to_tweet_id: "t2", text: "Confirmed by sources" },
    { timestamp: "2026-01-01T00:34:00Z", user_id: "u_d", tweet_id: "t5", kind: "reply", in_reply_to_tweet_id: "t3", mentions: ["u_root"], text: "@u_root any update?" },
  ];

  function initViralityDemo() {
    const button = $("#virality-btn");
    const input = $("#virality-input");
    if (!button || !input) return;
    $("#virality-sample-btn")?.addEventListener("click", () => {
      input.value = JSON.stringify(VIRALITY_SAMPLE, null, 2);
    });
    button.addEventListener("click", async () => {
      let events;
      try {
        events = JSON.parse(input.value.trim());
      } catch {
        renderViralityResult(null, "Input must be valid JSON.");
        return;
      }
      if (!Array.isArray(events) || !events.length) {
        renderViralityResult(null, "Provide a non-empty JSON array of events.");
        return;
      }
      setBusy(button, true, "FORECAST_SPREAD");
      try {
        const result = await request("/v1/virality", { method: "POST", body: JSON.stringify({ events }) });
        renderViralityResult(result, null);
      } catch (error) {
        renderViralityResult(null, error.message);
      } finally {
        setBusy(button, false, "FORECAST_SPREAD");
      }
    });
  }

  function renderViralityResult(result, errorMessage) {
    const container = $("#virality-result");
    if (!container) return;
    if (errorMessage) {
      container.innerHTML = `<span class="text-error">${escapeHtml(errorMessage)}</span>`;
      return;
    }
    const probs = result.probabilities || {};
    const bars = Object.keys(probs)
      .map((k) => `${escapeHtml(k)}: ${Number(probs[k]).toFixed(3)}`)
      .join(" · ");
    container.innerHTML = `<div class="flex flex-col gap-2">
      <span>SPREAD_FORECAST: <span class="font-bold">${escapeHtml(String(result.virality_label || "—").toUpperCase())}</span> (class ${escapeHtml(result.virality_class)})</span>
      <span class="text-on-surface-variant">P: ${bars}</span>
      <span class="text-on-surface-variant">cascade_size=${escapeHtml(result.cascade_size)} · window ${escapeHtml(result.window_type)}=${escapeHtml(result.window_value)}</span>
      <span class="text-on-surface-variant">${escapeHtml(result.disclaimer || "")}</span>
    </div>`;
  }

  async function loadEvaluatorStats() {
    try {
      const data = await request("/v1/stats");
      const values = {
        "#stat-total-facts": data.kb_fact_check_count ?? "—",
        "#stat-trust-orgs": data.fact_checker_orgs?.length ?? "—",
        "#stat-live-sources": data.total_registered_sources ?? "—",
        "#stat-ingest-stream": data.total_rss_feeds ?? "—"
      };
      Object.entries(values).forEach(([selector, value]) => {
        const element = $(selector);
        if (element) element.textContent = String(value);
      });
      const weights = data.fusion_weights || {};
      const weightIds = { content: "#wt-content", temporal: "#wt-temporal", source_credibility: "#wt-source", cross_source_disagreement: "#wt-cross" };
      Object.entries(weightIds).forEach(([key, selector]) => {
        const element = $(selector);
        if (element && weights[key] !== undefined && weights[key] !== null) {
          element.textContent = `${Math.round(Number(weights[key]) * 100)}%`;
        }
      });
    } catch {
      ["#stat-trust-orgs", "#stat-live-sources", "#stat-ingest-stream"].forEach((selector) => {
        const element = $(selector);
        if (element) element.textContent = "—";
      });
    }
  }

  async function loadExecutionLog() {
    const container = $("#execution-log-list");
    if (!container) return;
    try {
      const data = await request("/v1/stories/top?n=5");
      if (!data.stories?.length) {
        container.innerHTML = "<p class='p-8 text-center font-label-mono text-label-mono'>NO_EXECUTIONS_RECORDED</p>";
        return;
      }
      container.innerHTML = data.stories.map((story) => executionRow(story)).join("");
    } catch (error) {
      container.innerHTML = renderError(error.message);
    }
  }

  function evidenceDetails(result) {
    const parts = [];
    const breakdown = result.score_breakdown;
    if (breakdown && typeof breakdown === "object") {
      const rows = ["content_score", "temporal_score", "source_score", "cross_source_score"]
        .filter((key) => breakdown[key] !== undefined && breakdown[key] !== null)
        .map((key) => `${key.replace("_score", "")}: ${breakdown[key]}`);
      if (rows.length) parts.push(`<div>FUSION { ${escapeHtml(rows.join(" // "))} }</div>`);
      if (breakdown.rag_verdict) parts.push(`<div>RAG: ${escapeHtml(String(breakdown.rag_verdict))} @ ${escapeHtml(String(breakdown.rag_confidence ?? "?"))}</div>`);
      if (breakdown.fact_checker_verdict) parts.push(`<div>TIER0: ${escapeHtml(String(breakdown.fact_checker_verdict))}</div>`);
    }
    if (Array.isArray(result.sources) && result.sources.length) {
      const names = result.sources.map((s) => `${s.name || "?"}(T${s.tier ?? "?"})`).join(", ");
      parts.push(`<div>SOURCES: ${escapeHtml(names)}</div>`);
    }
    if (result.fact_check_source) {
      const title = result.fact_check_title || result.fact_check_source;
      parts.push(result.fact_check_url
        ? `<div>FACT_CHECK: <a class="underline" href="${escapeHtml(result.fact_check_url)}" target="_blank" rel="noopener">${escapeHtml(title)}</a></div>`
        : `<div>FACT_CHECK: ${escapeHtml(title)}</div>`);
    }
    if (result.tgnn_score !== undefined && result.tgnn_score !== null) parts.push(`<div>TEMPORAL_RISK: ${escapeHtml(String(result.tgnn_score))}${result.cib_detected ? " // CIB_DETECTED" : ""}</div>`);
    else if (result.cib_detected) parts.push(`<div>CIB_DETECTED</div>`);
    if (!parts.length) return "";
    return `<details class="col-span-full opacity-80"><summary class="cursor-pointer uppercase">Evidence</summary><div class="pt-1 space-y-1">${parts.join("")}</div></details>`;
  }

  function executionRow(result) {
    return `<article class="grid grid-cols-1 md:grid-cols-[10rem_1fr_auto] gap-3 border-b-[1.5px] border-primary p-4 font-label-mono text-label-mono">
      <span data-verdict="${verdictClass(result.label)}">${escapeHtml(result.label)}</span>
      <span>${escapeHtml(result.headline)}</span>
      <span>${Math.round(Number(result.confidence || 0) * 100)}%</span>
      ${evidenceDetails(result)}
    </article>`;
  }

  function appendExecution(result, errorMessage) {
    const container = $("#execution-log-list");
    if (!container) return;
    if (errorMessage) {
      container.insertAdjacentHTML("afterbegin", renderError(errorMessage));
      return;
    }
    const empty = $("p", container);
    if (empty?.textContent.includes("LOADING") || empty?.textContent.includes("NO_EXECUTIONS")) empty.remove();
    container.insertAdjacentHTML("afterbegin", executionRow(result));
  }

  function initMonitoring() {
    const strictToggle = $("#strict-toggle");
    let strict = false;
    strictToggle?.setAttribute("aria-pressed", "false");
    strictToggle?.addEventListener("click", () => {
      strict = !strict;
      strictToggle.setAttribute("aria-pressed", String(strict));
      strictToggle.classList.toggle("bg-bg-sage", strict);
      strictToggle.classList.toggle("bg-background", !strict);
      const knob = $("div", strictToggle);
      knob?.classList.toggle("right-[3px]", strict);
      knob?.classList.toggle("left-[3px]", !strict);
    });

    const activateTab = (selected, updateHash = true) => {
      $$(".mon-tab").forEach((item) => {
        const active = item.dataset.tab === selected;
        item.classList.toggle("bg-bg-sage", active);
        item.setAttribute("aria-selected", String(active));
      });
      $$(".mon-panel").forEach((panel) => {
        const active = panel.id === `tab-${selected}`;
        panel.classList.toggle("hidden", !active);
        panel.classList.toggle("flex", active);
      });
      if (updateHash && window.location.hash !== `#${selected}`) {
        window.history.replaceState(null, "", `#${selected}`);
      }
      if (selected === "flagged") void loadFlaggedStories();
      if (selected === "overview") void loadOverview();
    };

    $$(".mon-tab").forEach((tab) => tab.addEventListener("click", () => activateTab(tab.dataset.tab)));

    const hashTab = window.location.hash.slice(1);
    activateTab(document.getElementById(`tab-${hashTab}`) ? hashTab : "checker", false);

    const input = $("#mon-input");
    const scan = $("#deep-scan-btn");
    scan?.addEventListener("click", async () => {
      const text = input?.value.trim() || "";
      if (text.length < 10) {
        renderMonitoringError("Enter at least 10 characters before running a deep scan.");
        return;
      }
      setBusy(scan, true, "Initiate Deep Scan");
      try {
        const language = $("#mon-lang")?.value || "en";
        const result = await request(`/v1/check${strict ? "?strict=true" : ""}`, {
          method: "POST",
          body: JSON.stringify({ text, lang: language })
        });
        renderMonitoringVerdict(result);
      } catch (error) {
        renderMonitoringError(error.message);
      } finally {
        setBusy(scan, false, "Initiate Deep Scan");
      }
    });

    $("#ingest-vol")?.addEventListener("change", () => void loadFlaggedStories());
    void loadFlaggedStories();
  }

  function renderMonitoringVerdict(result) {
    const label = verdictClass(result.label);
    const verdict = $("#mon-verdict");
    const confidence = $("#mon-confidence");
    const analysis = $("#mon-analysis");
    const timestamp = $("#mon-timestamp");
    if (verdict) {
      verdict.dataset.verdict = label;
      verdict.textContent = `DETECTED: ${label}`;
    }
    if (confidence) confidence.innerHTML = `${Math.round(Number(result.confidence || 0) * 100)}<span class="text-4xl">%</span>`;
    if (analysis) analysis.innerHTML = `<p>${escapeHtml(result.explanation)}</p>${result.coverage_warning ? `<p class="font-label-mono text-sm border-l-4 border-secondary-container pl-3 py-1">${escapeHtml(result.coverage_warning)}</p>` : ""}${evidenceDetails(result)}`;
    if (timestamp) {
      const checkedAt = result.checked_at ? new Date(result.checked_at) : null;
      const valid = checkedAt && !Number.isNaN(checkedAt.getTime());
      timestamp.textContent = `T_STAMP: ${valid ? timestampFormatter.format(checkedAt) : "—"}`;
    }
  }

  function renderMonitoringError(message) {
    const analysis = $("#mon-analysis");
    if (analysis) analysis.innerHTML = renderError(message);
  }

  async function loadFlaggedStories() {
    const container = $("#flagged-list");
    if (!container) return;
    const range = Number($("#ingest-vol")?.value || 20);
    const n = Math.max(1, Math.min(100, range));
    const scanned = $("#claims-scanned");
    try {
      const data = await request(`/v1/stories/top?n=${n}`);
      const stories = data.stories || [];
      if (scanned) scanned.textContent = String(stories.length);
      container.innerHTML = stories.length
        ? stories.map((story) => executionRow(story)).join("")
        : "<p class='font-label-mono text-label-mono uppercase text-on-surface-variant p-8 text-center'>NO_FLAGGED_STORIES</p>";
    } catch (error) {
      if (scanned) scanned.textContent = "—";
      container.innerHTML = renderError(error.message);
    }
  }

  async function loadOverview() {
    try {
      const data = await request("/v1/stats");
      const fields = {
        "#ov-kb": data.kb_fact_check_count,
        "#ov-orgs": data.fact_checker_orgs?.length,
        "#ov-sources": data.total_registered_sources,
        "#ov-feeds": data.total_rss_feeds,
        "#ov-weights": Object.entries(data.fusion_weights || {}).map(([name, value]) => `${name}: ${Math.round(value * 100)}%`).join(" // ")
      };
      Object.entries(fields).forEach(([selector, value]) => {
        const element = $(selector);
        if (element) element.textContent = value ?? "—";
      });
    } catch (error) {
      const grid = $("#overview-grid");
      if (grid) grid.insertAdjacentHTML("beforeend", renderError(error.message));
    }
  }

  function populateHeroGrid() {
    const grid = $("#hero-grid");
    if (!grid || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    for (let index = 0; index < 18; index += 1) {
      const cell = document.createElement("div");
      cell.className = "border border-primary/20";
      cell.style.gridColumn = String((index * 7) % 12 + 1);
      cell.style.gridRow = String((index * 5) % 6 + 1);
      grid.appendChild(cell);
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    initMobileNav();
    void updateHealthStatus();
    initHome();
    initEvaluator();
    initMonitoring();
    populateHeroGrid();
  });
})();
