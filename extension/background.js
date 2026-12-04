import { DEFAULT_SETTINGS, checkClaim, validateClaim, verdictView } from "./lib/api.js";
import { renderOverlay } from "./lib/overlay.js";

const MENU_ID = "netsentry-check";

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({
    id: MENU_ID,
    title: "Check with NetSentry",
    contexts: ["selection"],
  });
});

async function getSettings() {
  const stored = await chrome.storage.sync.get(DEFAULT_SETTINGS);
  return { ...DEFAULT_SETTINGS, ...stored };
}

function show(tabId, payload) {
  return chrome.scripting.executeScript({ target: { tabId }, func: renderOverlay, args: [payload] });
}

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  if (info.menuItemId !== MENU_ID || !tab?.id) return;

  const checked = validateClaim(info.selectionText);
  if (!checked.ok) {
    await show(tab.id, { tone: "error", title: "Too short", body: checked.error, autoHideMs: 6000 });
    return;
  }

  await show(tab.id, { tone: "loading", title: "Checking…", claim: checked.claim });
  try {
    const settings = await getSettings();
    const verdict = verdictView(await checkClaim(settings, checked.claim, info.pageUrl ?? tab.url));
    await show(tab.id, {
      tone: verdict.tone,
      title: `${verdict.label} · ${verdict.confidencePct}%`,
      claim: checked.claim,
      body: verdict.explanation,
      warning: verdict.warning ?? (verdict.coordinated ? "Spread pattern resembles coordinated amplification." : null),
      link: verdict.factCheck,
      foot: "Automated assessment — verify with trusted sources.",
    });
  } catch (error) {
    await show(tab.id, { tone: "error", title: "Check failed", claim: checked.claim, body: error.message });
  }
});
