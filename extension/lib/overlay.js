// Injected into the page (via chrome.scripting) to show a verdict card.
// Self-contained and rendered inside a closed shadow root so page CSS cannot
// break it and it cannot leak styles into the page. All text goes through
// textContent (never HTML parsing), so verdict text cannot inject markup.

export function renderOverlay(payload) {
  const ID = "netsentry-overlay-host";
  document.getElementById(ID)?.remove();

  const host = document.createElement("div");
  host.id = ID;
  host.style.cssText = "all:initial;position:fixed;z-index:2147483647;top:16px;right:16px;";
  const root = host.attachShadow({ mode: "closed" });

  const tones = { bad: "#ba1a1a", good: "#2e7d4f", neutral: "#5b5b5b", error: "#ba1a1a", loading: "#1c1b1b" };
  const style = document.createElement("style");
  style.textContent = `
    .card{box-sizing:border-box;width:340px;max-width:calc(100vw - 32px);background:#fdf8f8;color:#1c1b1b;
      border:1.5px solid #000;box-shadow:6px 6px 0 #000;font:14px/1.45 system-ui,sans-serif;padding:14px}
    .top{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;
      font:700 11px/1 ui-monospace,monospace;letter-spacing:.12em;text-transform:uppercase}
    button.x{all:unset;cursor:pointer;font-size:16px;line-height:1;padding:2px 6px}
    .badge{display:inline-block;color:#fff;padding:3px 8px;font:700 12px/1.2 ui-monospace,monospace;
      letter-spacing:.08em;text-transform:uppercase;margin-bottom:8px}
    .claim{color:#555;font-size:12px;margin:0 0 8px;border-left:3px solid #fc6c27;padding-left:8px}
    p{margin:0 0 8px}.warn{background:#fff1e8;border-left:3px solid #fc6c27;padding:6px 8px;font-size:12px}
    a{color:#000;font-weight:600}.foot{font:11px ui-monospace,monospace;color:#555;margin-top:6px}`;
  root.append(style);

  const card = document.createElement("div");
  card.className = "card";
  const top = document.createElement("div");
  top.className = "top";
  const brand = document.createElement("span");
  brand.textContent = "NetSentry";
  const close = document.createElement("button");
  close.className = "x";
  close.textContent = "×";
  close.setAttribute("aria-label", "Close");
  close.addEventListener("click", () => host.remove());
  top.append(brand, close);
  card.append(top);

  const badge = document.createElement("div");
  badge.className = "badge";
  badge.style.background = tones[payload.tone] ?? tones.neutral;
  badge.textContent = payload.title;
  card.append(badge);

  if (payload.claim) {
    const claim = document.createElement("p");
    claim.className = "claim";
    claim.textContent = payload.claim.length > 140 ? payload.claim.slice(0, 137) + "…" : payload.claim;
    card.append(claim);
  }
  if (payload.body) {
    const body = document.createElement("p");
    body.textContent = payload.body;
    card.append(body);
  }
  if (payload.warning) {
    const warn = document.createElement("p");
    warn.className = "warn";
    warn.textContent = payload.warning;
    card.append(warn);
  }
  if (payload.link) {
    const p = document.createElement("p");
    const a = document.createElement("a");
    a.href = payload.link.url;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    a.textContent = payload.link.title;
    p.append(a);
    card.append(p);
  }
  if (payload.foot) {
    const foot = document.createElement("div");
    foot.className = "foot";
    foot.textContent = payload.foot;
    card.append(foot);
  }
  root.append(card);
  (document.body || document.documentElement).append(host);
  if (payload.autoHideMs) setTimeout(() => host.remove(), payload.autoHideMs);
}
