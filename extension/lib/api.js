// Pure helpers shared by the service worker, popup and options page.
// No browser APIs are touched here, so everything is unit-testable under Node.

export const DEFAULT_SETTINGS = Object.freeze({
  apiBase: "http://localhost:8000",
  apiKey: "demo-key-2026",
});

export const MIN_CLAIM_LENGTH = 10;
export const MAX_CLAIM_LENGTH = 5000;

export const VERDICTS = Object.freeze({
  FAKE: { label: "Likely false", tone: "bad" },
  REAL: { label: "Likely true", tone: "good" },
  UNVERIFIED: { label: "Not enough evidence", tone: "neutral" },
});

/** Normalise a user-typed API address; returns null if it is not a usable http(s) URL. */
export function normaliseBaseUrl(input) {
  const raw = String(input ?? "").trim();
  if (!raw) return null;
  // Anything that already carries a scheme (other than "host:port") is used as-is
  // and then rejected below unless it is http(s) — never silently re-prefixed.
  const hasScheme = /^[a-z][a-z0-9+.-]*:(?!\d+(\/|$))/i.test(raw);
  const withScheme = hasScheme ? raw : `https://${raw}`;
  try {
    const url = new URL(withScheme);
    if (url.protocol !== "http:" && url.protocol !== "https:") return null;
    return url.origin + url.pathname.replace(/\/+$/, "");
  } catch {
    return null;
  }
}

/** Collapse whitespace and clamp to the API's accepted length. */
export function cleanClaim(text) {
  const collapsed = String(text ?? "").replace(/\s+/g, " ").trim();
  return collapsed.slice(0, MAX_CLAIM_LENGTH);
}

export function validateClaim(text) {
  const claim = cleanClaim(text);
  if (claim.length < MIN_CLAIM_LENGTH) {
    return { ok: false, error: `Select at least ${MIN_CLAIM_LENGTH} characters to check.` };
  }
  return { ok: true, claim };
}

/** Build the fetch() arguments for POST /v1/check. */
export function buildCheckRequest(settings, text, pageUrl) {
  const base = normaliseBaseUrl(settings.apiBase);
  if (!base) throw new Error("Set a valid API address in the extension options.");
  const body = { text: cleanClaim(text) };
  if (pageUrl && /^https?:\/\//i.test(pageUrl)) body.url = pageUrl.slice(0, 2000);
  return {
    url: `${base}/v1/check`,
    init: {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-API-Key": settings.apiKey || "" },
      body: JSON.stringify(body),
    },
  };
}

/** Turn a failed response / network error into a message a person can act on. */
export function describeFailure(status, detail, origin = "the configured address") {
  if (status === 404) {
    return `Nothing at ${origin} answers /v1/check, so it is probably not the NetSentry API (is another app using that port?). Open the extension options, set the right address and press Test connection.`;
  }
  if (status === 401 || status === 403) return "The API key was rejected. Check it in the extension options.";
  if (status === 429) return "Rate limit reached. Please wait a minute and try again.";
  if (status === 422) return "That text could not be checked. Try selecting a longer passage.";
  if (status >= 500) return "The NetSentry server had a problem. Please try again shortly.";
  return typeof detail === "string" && detail ? detail : "Something went wrong.";
}

const LOCAL_HOSTS = new Set(["localhost", "127.0.0.1", "[::1]"]);
const LOCAL_PORTS = [8000, 8001, 8002, 8003, 8004, 8005, 8080];

/**
 * When the configured address is a local one and fails, look for a NetSentry server on the
 * usual local ports and return its origin (or null). Only the unauthenticated /v1/health
 * endpoint is contacted, and only on localhost; nothing is sent to it.
 */
export async function findLocalServer(configuredBase, fetchImpl = fetch, ports = LOCAL_PORTS) {
  let configured;
  try { configured = new URL(configuredBase); } catch { return null; }
  if (!LOCAL_HOSTS.has(configured.hostname)) return null;

  for (const port of ports) {
    const origin = `${configured.protocol}//${configured.hostname}:${port}`;
    if (origin === configured.origin) continue;
    try {
      const response = await fetchImpl(`${origin}/v1/health`, { signal: AbortSignal.timeout(800) });
      if (!response.ok) continue;
      const body = await response.json();
      if (body && body.api_version === "v1" && typeof body.status === "string") return origin;
    } catch { /* nothing (or not JSON) on that port */ }
  }
  return null;
}

/**
 * Ask a server what it is (FastAPI publishes /openapi.json). Returns
 * { title, version, hasCheck } or null when it cannot say. Used only to make
 * error messages specific ("that is 'some other project'") — never to decide
 * anything on the user's behalf.
 */
export async function identifyServer(base, fetchImpl = fetch) {
  try {
    const response = await fetchImpl(`${base}/openapi.json`, { signal: AbortSignal.timeout(1500) });
    if (!response.ok) return null;
    const doc = await response.json();
    if (!doc || typeof doc !== "object" || !doc.paths) return null;
    return {
      title: String(doc.info?.title ?? "unknown"),
      version: String(doc.info?.version ?? ""),
      hasCheck: Boolean(doc.paths["/v1/check"]),
    };
  } catch {
    return null;
  }
}

function describeIdentity(identity) {
  if (!identity) return "";
  return ` The server at that address identifies itself as "${identity.title}"${identity.version ? ` ${identity.version}` : ""}.`;
}

async function localHint(base, fetchImpl) {
  const found = await findLocalServer(base, fetchImpl);
  return found ? ` A NetSentry server is running at ${found} — set that address in the extension options.` : "";
}

/** Run a check against the API. `fetchImpl` is injectable for tests. */
export async function checkClaim(settings, text, pageUrl, fetchImpl = fetch) {
  const { url, init } = buildCheckRequest(settings, text, pageUrl);
  const origin = new URL(url).origin;
  let response;
  try {
    response = await fetchImpl(url, init);
  } catch {
    throw new Error(`Could not reach the NetSentry server at ${origin}. Is it running on that address and port? You can change it in the extension options.${await localHint(origin, fetchImpl)}`);
  }
  if (!response.ok) {
    let detail = null;
    try { detail = (await response.json()).detail; } catch { /* non-JSON error body */ }
    let extra = "";
    if (response.status === 404) {
      extra = describeIdentity(await identifyServer(origin, fetchImpl)) + (await localHint(origin, fetchImpl));
    }
    throw new Error(describeFailure(response.status, detail, origin) + extra);
  }
  return response.json();
}

/**
 * Check that the configured server is reachable and the API key is accepted.
 * Returns { ok, message } — never throws, so the options page can show it directly.
 */
export async function testConnection(settings, fetchImpl = fetch) {
  const base = normaliseBaseUrl(settings.apiBase);
  if (!base) return { ok: false, message: "That address is not a valid http(s) URL." };

  try {
    const health = await fetchImpl(`${base}/v1/health`);
    if (!health.ok) {
      const identity = describeIdentity(await identifyServer(base, fetchImpl));
      return { ok: false, message: `Server answered ${health.status} on /v1/health. Is this a NetSentry server?${identity}${await localHint(base, fetchImpl)}` };
    }
  } catch {
    return { ok: false, message: `Could not reach ${base}. Is the server running on that address and port?${await localHint(base, fetchImpl)}` };
  }

  try {
    const probe = await fetchImpl(`${base}/v1/stories/top?n=1`, { headers: { "X-API-Key": settings.apiKey || "" } });
    if (probe.status === 401 || probe.status === 403) {
      return { ok: false, message: `Server reached at ${base}, but the API key was rejected. Check the key.` };
    }
    if (!probe.ok) return { ok: false, message: `Server reached at ${base}, but returned ${probe.status}.` };
  } catch {
    return { ok: false, message: `Lost the connection to ${base} while checking the key.` };
  }

  const identity = await identifyServer(base, fetchImpl);
  if (identity && !identity.hasCheck) {
    return {
      ok: false,
      message: `Server at ${base} is up but is "${identity.title}" ${identity.version}, and it has no /v1/check endpoint. Wrong server, or an older NetSentry version: update and restart it.`,
    };
  }
  const label = identity ? ` ("${identity.title}" ${identity.version})` : "";
  return { ok: true, message: `Connected to ${base}${label}. Server is up and the API key is accepted.` };
}

export function verdictView(verdict) {
  const meta = VERDICTS[verdict.label] ?? VERDICTS.UNVERIFIED;
  return {
    label: meta.label,
    tone: meta.tone,
    confidencePct: Math.round((verdict.confidence ?? 0) * 100),
    explanation: verdict.explanation ?? "",
    warning: verdict.coverage_warning ?? null,
    coordinated: Boolean(verdict.cib_detected),
    factCheck: verdict.fact_check_url
      ? { url: verdict.fact_check_url, title: verdict.fact_check_title || verdict.fact_check_source || "Fact-check" }
      : null,
  };
}
