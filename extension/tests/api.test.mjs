// Run with: node --test extension/tests/*.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import {
  buildCheckRequest, checkClaim, cleanClaim, describeFailure, findLocalServer, identifyServer, normaliseBaseUrl, testConnection, validateClaim, verdictView,
} from "../lib/api.js";

const settings = { apiBase: "http://localhost:8000/", apiKey: "k" };

test("normaliseBaseUrl accepts http(s) and trims trailing slashes", () => {
  assert.equal(normaliseBaseUrl("http://localhost:8000/"), "http://localhost:8000");
  assert.equal(normaliseBaseUrl("example.com/api//"), "https://example.com/api");
  assert.equal(normaliseBaseUrl("  https://a.b  "), "https://a.b");
});

test("normaliseBaseUrl rejects junk and non-http schemes", () => {
  for (const bad of ["", "   ", null, undefined, "javascript:alert(1)", "ftp://x.y", "http://"]) {
    assert.equal(normaliseBaseUrl(bad), null, String(bad));
  }
});

test("cleanClaim collapses whitespace and clamps length", () => {
  assert.equal(cleanClaim("  a \n\t b  "), "a b");
  assert.equal(cleanClaim("x".repeat(6000)).length, 5000);
});

test("validateClaim enforces the minimum length", () => {
  assert.equal(validateClaim("short").ok, false);
  const ok = validateClaim("this is a long enough claim");
  assert.equal(ok.ok, true);
});

test("buildCheckRequest targets /v1/check with key and optional page url", () => {
  const { url, init } = buildCheckRequest(settings, "some claim text here", "https://news.example/a");
  assert.equal(url, "http://localhost:8000/v1/check");
  assert.equal(init.headers["X-API-Key"], "k");
  assert.deepEqual(JSON.parse(init.body), { text: "some claim text here", url: "https://news.example/a" });
});

test("buildCheckRequest omits non-http page urls and rejects a bad base", () => {
  const { init } = buildCheckRequest(settings, "some claim text here", "chrome://extensions");
  assert.equal("url" in JSON.parse(init.body), false);
  assert.throws(() => buildCheckRequest({ apiBase: "nope:" }, "some claim text here"));
});

test("describeFailure gives actionable messages", () => {
  assert.match(describeFailure(401), /API key/);
  assert.match(describeFailure(429), /Rate limit/);
  assert.match(describeFailure(503), /server/);
  assert.equal(describeFailure(400, "bad input"), "bad input");
});

test("checkClaim returns JSON on success", async () => {
  const fetchImpl = async () => ({ ok: true, json: async () => ({ label: "FAKE", confidence: 0.9 }) });
  assert.deepEqual(await checkClaim(settings, "some claim text here", null, fetchImpl), { label: "FAKE", confidence: 0.9 });
});

test("checkClaim maps HTTP and network failures to readable errors", async () => {
  const unauthorized = async () => ({ ok: false, status: 401, json: async () => ({ detail: "x" }) });
  await assert.rejects(checkClaim(settings, "some claim text here", null, unauthorized), /API key/);
  const down = async () => { throw new TypeError("fetch failed"); };
  await assert.rejects(checkClaim(settings, "some claim text here", null, down), /Could not reach/);
});

test("verdictView maps labels, confidence and fact-check links", () => {
  const v = verdictView({
    label: "FAKE", confidence: 0.876, explanation: "e", coverage_warning: "w", cib_detected: true,
    fact_check_url: "https://x.y/z", fact_check_title: "T",
  });
  assert.deepEqual(v, {
    label: "Likely false", tone: "bad", confidencePct: 88, explanation: "e", warning: "w",
    coordinated: true, factCheck: { url: "https://x.y/z", title: "T" },
  });
  assert.equal(verdictView({ label: "???" }).tone, "neutral");
  assert.equal(verdictView({ label: "REAL" }).factCheck, null);
});

test("network errors name the address that was tried", async () => {
  const down = async () => { throw new TypeError("fetch failed"); };
  await assert.rejects(
    checkClaim({ apiBase: "http://localhost:8001", apiKey: "k" }, "some claim text here", null, down),
    /localhost:8001/,
  );
});

const reply = (status) => async () => ({ ok: status >= 200 && status < 300, status });

test("testConnection: success needs health ok and key accepted", async () => {
  const r = await testConnection({ apiBase: "localhost:8001", apiKey: "k" }, reply(200));
  assert.equal(r.ok, true);
  assert.match(r.message, /8001/);
});

test("testConnection: unreachable server", async () => {
  const down = async () => { throw new TypeError("fetch failed"); };
  const r = await testConnection({ apiBase: "http://localhost:8000", apiKey: "k" }, down);
  assert.equal(r.ok, false);
  assert.match(r.message, /Could not reach http:\/\/localhost:8000/);
});

test("testConnection: server up but key rejected", async () => {
  const fetchImpl = async (url) => (url.endsWith("/v1/health") ? { ok: true, status: 200 } : { ok: false, status: 401 });
  const r = await testConnection({ apiBase: "http://localhost:8000", apiKey: "wrong" }, fetchImpl);
  assert.equal(r.ok, false);
  assert.match(r.message, /API key was rejected/);
});

test("testConnection: not a NetSentry server / bad address", async () => {
  assert.equal((await testConnection({ apiBase: "http://localhost:8000", apiKey: "k" }, reply(404))).ok, false);
  assert.equal((await testConnection({ apiBase: "ftp://x", apiKey: "k" }, reply(200))).ok, false);
});

// A fake network: only the listed origins answer, each with its own /v1/health body.
const network = (hosts) => async (url) => {
  const origin = new URL(url).origin;
  const host = hosts[origin];
  if (!host) throw new TypeError("connection refused");
  return host(new URL(url).pathname);
};
const json = (status, body) => ({ ok: status < 300, status, json: async () => body });
const openapi = (title, paths) => json(200, { info: { title, version: "1.0.0" }, paths });
const netsentry = (path) => {
  if (path === "/v1/health") return json(200, { status: "ok", api_version: "v1" });
  if (path === "/openapi.json") return openapi("India Fake News Detection API", { "/v1/check": {}, "/v1/health": {} });
  return json(200, {});
};
const otherApp = (path) => (path === "/openapi.json" ? openapi("some other project", { "/": {} }) : json(404, { detail: "Not Found" }));

test("404 explains that the address is probably not NetSentry", () => {
  const message = describeFailure(404, "Not Found", "http://localhost:8000");
  assert.match(message, /http:\/\/localhost:8000/);
  assert.match(message, /not the NetSentry API/);
});

test("findLocalServer finds NetSentry on another local port and skips the configured one", async () => {
  const fetchImpl = network({ "http://localhost:8000": otherApp, "http://localhost:8001": netsentry });
  assert.equal(await findLocalServer("http://localhost:8000", fetchImpl), "http://localhost:8001");
});

test("findLocalServer ignores servers that are not NetSentry and returns null when none exist", async () => {
  const notNetsentry = () => json(200, { status: "ok" });           // no api_version
  assert.equal(await findLocalServer("http://localhost:8000", network({ "http://localhost:8001": notNetsentry })), null);
  assert.equal(await findLocalServer("http://localhost:8000", network({})), null);
});

test("findLocalServer never probes non-local hosts", async () => {
  let calls = 0;
  const fetchImpl = async () => { calls += 1; return json(200, { status: "ok", api_version: "v1" }); };
  assert.equal(await findLocalServer("https://example.com", fetchImpl), null);
  assert.equal(calls, 0);
});

test("a 404 from another app on the default port points the user at the NetSentry server", async () => {
  const fetchImpl = network({ "http://localhost:8000": otherApp, "http://localhost:8001": netsentry });
  await assert.rejects(
    checkClaim({ apiBase: "http://localhost:8000", apiKey: "k" }, "some claim text here", null, fetchImpl),
    (error) => /not the NetSentry API/.test(error.message) && /running at http:\/\/localhost:8001/.test(error.message),
  );
});

test("an unreachable local port also suggests where NetSentry is running", async () => {
  const fetchImpl = network({ "http://localhost:8001": netsentry });
  await assert.rejects(
    checkClaim({ apiBase: "http://localhost:8000", apiKey: "k" }, "some claim text here", null, fetchImpl),
    /Could not reach .*8000.*running at http:\/\/localhost:8001/s,
  );
});

test("testConnection suggests the right address when another app holds the port", async () => {
  const fetchImpl = network({ "http://localhost:8000": otherApp, "http://localhost:8001": netsentry });
  const result = await testConnection({ apiBase: "http://localhost:8000", apiKey: "k" }, fetchImpl);
  assert.equal(result.ok, false);
  assert.match(result.message, /running at http:\/\/localhost:8001/);
});

test("no hint is added when nothing else is running", async () => {
  const fetchImpl = network({ "http://localhost:8000": otherApp });
  await assert.rejects(
    checkClaim({ apiBase: "http://localhost:8000", apiKey: "k" }, "some claim text here", null, fetchImpl),
    (error) => !/running at/.test(error.message),
  );
});

test("identifyServer reads the title and whether /v1/check exists", async () => {
  const ns = await identifyServer("http://localhost:8001", network({ "http://localhost:8001": netsentry }));
  assert.deepEqual(ns, { title: "India Fake News Detection API", version: "1.0.0", hasCheck: true });
  const other = await identifyServer("http://localhost:8000", network({ "http://localhost:8000": otherApp }));
  assert.equal(other.title, "some other project");
  assert.equal(other.hasCheck, false);
});

test("identifyServer returns null for non-FastAPI servers and failures", async () => {
  assert.equal(await identifyServer("http://localhost:8000", network({})), null);
  assert.equal(await identifyServer("http://localhost:8000", network({ "http://localhost:8000": () => json(404, {}) })), null);
  assert.equal(await identifyServer("http://localhost:8000", network({ "http://localhost:8000": () => json(200, { not: "openapi" }) })), null);
});

test("the 404 card names the app that is squatting on the port", async () => {
  const fetchImpl = network({ "http://localhost:8000": otherApp, "http://localhost:8001": netsentry });
  await assert.rejects(
    checkClaim({ apiBase: "http://localhost:8000", apiKey: "k" }, "some claim text here", null, fetchImpl),
    (error) => /identifies itself as "some other project"/.test(error.message) && /running at http:\/\/localhost:8001/.test(error.message),
  );
});

test("testConnection reports a server that is up but has no /v1/check", async () => {
  const oldNetsentry = (path) => (path === "/openapi.json" ? openapi("India Fake News Detection API", { "/v1/health": {} }) : netsentry(path));
  const result = await testConnection({ apiBase: "http://localhost:8001", apiKey: "k" }, network({ "http://localhost:8001": oldNetsentry }));
  assert.equal(result.ok, false);
  assert.match(result.message, /no \/v1\/check endpoint/);
});

test("testConnection success names the server it connected to", async () => {
  const result = await testConnection({ apiBase: "http://localhost:8001", apiKey: "k" }, network({ "http://localhost:8001": netsentry }));
  assert.equal(result.ok, true);
  assert.match(result.message, /India Fake News Detection API/);
});
