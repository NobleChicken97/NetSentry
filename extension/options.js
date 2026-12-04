import { DEFAULT_SETTINGS, normaliseBaseUrl, testConnection } from "./lib/api.js";

const $ = id => document.getElementById(id);
const status = msg => { $("status").textContent = msg; };

async function ensurePermission(apiBase) {
  const origin = new URL(apiBase).origin + "/*";
  // Call directly from the click handler so Chrome sees the user gesture.
  return chrome.permissions.request({ origins: [origin] });
}

chrome.storage.sync.get(DEFAULT_SETTINGS).then(s => {
  $("apiBase").value = s.apiBase;
  $("apiKey").value = s.apiKey;
});

$("save").addEventListener("click", async () => {
  const apiBase = normaliseBaseUrl($("apiBase").value);
  if (!apiBase) return status("Enter a valid address, e.g. http://localhost:8000");

  if (!(await ensurePermission(apiBase))) {
    return status("Permission to contact that address was declined.");
  }
  await chrome.storage.sync.set({ apiBase, apiKey: $("apiKey").value.trim() });
  status("Saved.");
});

// Tests whatever is currently typed in the form (saved or not).
$("test").addEventListener("click", async () => {
  const apiBase = normaliseBaseUrl($("apiBase").value);
  if (!apiBase) return status("Enter a valid address, e.g. http://localhost:8000");

  if (!(await ensurePermission(apiBase))) {
    return status("Permission to contact that address was declined.");
  }

  status("Testing…");
  const result = await testConnection({ apiBase, apiKey: $("apiKey").value.trim() });
  status(result.message);
});
