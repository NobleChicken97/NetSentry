# NetSentry browser extension

Select text on any page → right-click → **Check with NetSentry**. A verdict card
(Likely false / Likely true / Not enough evidence, confidence, plain-language
explanation, coverage warning, fact-check link) appears on the page. The toolbar
popup does the same for pasted text and pre-fills from your current selection.

- Chrome / Edge / Brave, Manifest V3, **no dependencies, no build step**
- Talks only to the API address you configure (default `http://localhost:8000`)
- Requests permission for any non-localhost host explicitly, at save time
- All verdict text is rendered with `textContent` inside a closed shadow root

## Install (developer mode)

1. Start the API: `python run.py --seed-demo`
2. Open `chrome://extensions`, enable **Developer mode**
3. **Load unpacked** → choose this `extension/` folder
4. If your API is not on `http://localhost:8000` (for example port 8001), open the extension's **Options**, set the address and key, and press **Test connection**. Any `localhost` / `127.0.0.1` port works without extra permission prompts; other hosts ask for permission when you save.

## Troubleshooting

| What the card says | Meaning |
|---|---|
| "Nothing at http://localhost:8000 answers /v1/check…" | Something is listening there, but it is not the NetSentry API. The message says what the server calls itself (read from its public `/openapi.json`, e.g. "some other project") and, if a NetSentry server is found on a nearby local port, where it is; set that address in Options. |
| "Could not reach the NetSentry server at …" | Nothing is listening on that address. Start the API or fix the address/port. |
| "The API key was rejected…" | The key in Options differs from the server's `API_MASTER_KEY`. |

The extension does not update itself when you pull new code: after updating the repo, press the reload icon on its card at `chrome://extensions`.

## Develop

```bash
node --test extension/tests/*.test.mjs   # unit tests for lib/api.js
```

`lib/api.js` holds all logic and touches no browser APIs; `background.js`,
`popup.js` and `options.js` are thin wrappers around it.

## Privacy

Selected text is sent to the configured NetSentry server and nowhere else. Nothing
is stored except the API address and key in `chrome.storage.sync`.
