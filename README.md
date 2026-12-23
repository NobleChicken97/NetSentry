# NetSentry — India Fake News Detection Platform

[![CI](https://github.com/NobleChicken97/NetSentry/actions/workflows/ci.yml/badge.svg)](https://github.com/NobleChicken97/NetSentry/actions/workflows/ci.yml)

NetSentry is an early-warning system for misinformation in India's news ecosystem. Paste a headline, a tweet, or a WhatsApp forward in English, Hindi, or one of seven other Indian languages, and the platform returns a verdict with a confidence score, a plain-language explanation, and the fact-check evidence behind it.

**Live demo:** <https://netsentry.noblechicken.me>

## What it does

- **Multilingual claim checking.** Language detection and multilingual sentence embeddings cover English, Hindi, Hinglish, Bengali, Tamil, Telugu, Marathi, Gujarati, and Punjabi. Languages with thinner fact-check coverage return a `coverage_warning` instead of overstating confidence.
- **Retrieval-augmented fact-checking.** Claims are matched against a Qdrant knowledge base built from Indian fact-checkers (AltNews, BOOM Live, Factly, Vishvas News, Newschecker, Fact Crescendo). A high-similarity match can override the heuristic score; a low-similarity result falls back to it.
- **Source and cross-source scoring.** Every story carries the credibility tier of the outlet that published it. Independent corroboration across sources raises the score; a lone low-tier claim does not inherit credibility it has not earned.
- **Temporal diffusion signals.** Cascade shape, growth rate, and depth produce early virality and amplification signals from the first minutes of spread.
- **Coordination detection.** User-behaviour similarity clusters flag groups amplifying the same story in a coordinated way.
- **Deterministic demo surface.** A master-key-gated ingestion endpoint replays a story one item at a time so every score and graph change can be inspected in the `/evaluator` page.
- **Browser extension.** Select text on any page, right-click, and get the same verdict in an overlay.

## Verdict semantics

| Label | Meaning |
|---|---|
| `FAKE` | Evidence points to a false or fabricated claim. |
| `REAL` | Evidence points to a genuine report. |
| `UNVERIFIED` | Not enough evidence either way. The system says so instead of guessing. |

Scores are fused from four signals: content `0.35`, temporal `0.20`, source `0.30`, cross-source `0.15`. The default decision thresholds are `FAKE >= 0.60` and `REAL <= 0.35`; Tier-0 fact-check verdicts and confident RAG matches apply explicit floors and ceilings on top.

## Architecture

```text
web/ (vanilla HTML/CSS/JS)      extension/ (Manifest V3)
             \                    /
              -> FastAPI api/ ----
                     |
              pipeline.process_item
                     |
  1. normalise + detect language            nlp/
  2. embed, deduplicate                      nlp/, core/
  3. cluster into a story                    graph/, db/
  4. score content, source, cross-source,    models/, actors/
     temporal                                ml/temporal/inference.py
  5. match against the fact-check KB         rag/
  6. fuse, apply gates and overrides         pipeline.py
                     |
             verdict JSON + UI
```

The API degrades gracefully: if Postgres, Redis, or Qdrant is unavailable it runs with an in-memory store and no cache, and the public site keeps working. The research temporal GNN under `ml/temporal/` is the long-term upgrade path; the live `tgnn_score` and `virality_score` fields come from deterministic graph features in `ml/temporal/inference.py`.

## Repository layout

```text
.
├── api/                 FastAPI app, routes, middleware, serializers
├── actors/              coordination detection: clusters, traces, adapters
├── alerts/              alert package (placeholder)
├── config/              settings, source registry, ML defaults
├── core/                deduplication
├── data/processed/      committed benchmark metrics (JSON)
├── db/                  Postgres store, Redis cache, models, migrations
├── extension/           Chrome/Edge/Brave Manifest V3 extension
├── graph/               temporal graph builder and adapters
├── ml/                  temporal GNN, PHEME loaders, features, LOEO eval
├── models/              detection engine, content classifier, trained heads
├── nlp/                 language detection, embeddings, contradiction guard
├── rag/                 knowledge base, ingester, scorer, backfill
├── scripts/             research, training, evaluation and QA entry points
├── sources/             RSS/API monitors (Twitter, Telegram, news)
├── tests/               unit, integration, blackbox, ML, RAG, smoke, e2e
├── web/                 public site, evaluator, monitoring dashboard
├── Dockerfile
├── docker-compose.yml   app + postgres + redis + qdrant + ingester
├── pipeline.py          scoring pipeline orchestrator
├── run.py               main entry point
├── pyproject.toml
├── pytest.ini
├── requirements.txt
└── .env.example
```

## Quick start

Requires Python 3.11 or newer.

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create the environment file and set the API key the bundled frontend expects:

```bash
cp .env.example .env        # Windows: copy .env.example .env
```

```dotenv
API_MASTER_KEY=demo-key-2026
```

Start the API with seeded demo stories:

```bash
python run.py --seed-demo
```

Open <http://localhost:8000>. The first run downloads the `paraphrase-multilingual-MiniLM-L12-v2` embedding model (about 470 MB) from Hugging Face.

Other entry points:

```bash
python run.py                  # API only
python run.py --with-pipeline  # API plus background feed polling
```

### Docker Compose

```bash
cp .env.example .env
# set API_MASTER_KEY=demo-key-2026 in .env
docker compose up -d --build
```

The app is published at <http://localhost:8001>. The stack includes Postgres, Redis, Qdrant, the API, and a recurring knowledge-base ingester. The API health check has a 300-second start period because the first model load is slow.

## Configuration

Copy `.env.example` to `.env`. Only `API_MASTER_KEY` is required for the demo.

| Variable | Default | Purpose |
|---|---|---|
| `API_MASTER_KEY` | none | Master key accepted by every authenticated endpoint. Set it. |
| `DATABASE_URL` | `postgresql+asyncpg://postgres:postgres@localhost:5432/fakenews` | Postgres connection; falls back to in-memory. |
| `REDIS_URL` | `redis://localhost:6379/0` | Rate-limit and cache backend. |
| `QDRANT_URL` | `http://localhost:6333` | Vector store for the fact-check knowledge base. |
| `RAG_ENABLED` | `true` | Set `false` to run without retrieval. |
| `GROQ_API_KEY` | unset | Optional LLM tie-breaker for mid-similarity RAG matches. |
| `FAKE_THRESHOLD` | `0.60` | Score at or above which the verdict is `FAKE`. |
| `REAL_THRESHOLD` | `0.35` | Score at or below which the verdict is `REAL`. |
| `CORS_ORIGINS` | localhost origins | Comma-separated allowed origins. |
| `RATE_LIMIT_PER_MIN` | `60` | Per-key request limit. |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`. |
| `APP_PORT` | `8001` | Host port for the Docker app service. |

Never commit a real `.env`. `.env.example` contains placeholders only.

## API

Authenticated endpoints require `X-API-Key: <API_MASTER_KEY>`. Interactive OpenAPI docs are served at `/docs` and `/redoc`.

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/` | no | Public claim checker. |
| GET | `/evaluator` | no | Technical view with full score breakdowns and the ingestion demo. |
| GET | `/monitoring` | no | Feed and pipeline monitoring dashboard. |
| GET | `/soon` | no | Placeholder for unfinished sections. |
| GET | `/v1/health` | no | Uptime and dependency status. |
| POST | `/v1/check` | yes | Check one claim and return a verdict. |
| GET | `/v1/stories/top` | yes | Top clustered stories. |
| GET | `/v1/stories/{id}` | yes | One story with its evidence. |
| GET | `/v1/stats` | yes | Pipeline and store statistics. |
| POST | `/v1/virality` | yes | Virality forecast for a propagation sample. |
| GET | `/v1/virality/benchmark` | yes | Committed leave-one-event-out benchmark. |
| POST | `/v1/ingest` | yes | Feed one item into the demo ingestion timeline. |
| GET | `/v1/ingest/timeline` | yes | Recorded demo events with per-step snapshots. |
| GET | `/v1/ingest/graph` | yes | Current cluster graph. |
| GET | `/v1/ingest/state` | yes | Current cluster items, actors, and graph. |
| GET | `/v1/ingest/scenario` | yes | Shipped demo scenarios. |
| POST | `/v1/ingest/replay` | yes | Replay a scenario end to end. |
| POST | `/v1/ingest/reset` | yes | Clear the in-memory demo timeline. |
| GET | `/v1/ingest/sources` | yes | Valid source keys. |
| GET | `/review` | no | Analyst review queue. |
| POST | `/v1/feedback` | yes | Record an analyst label, confidence, evidence opened, and time. |
| GET | `/v1/feedback/stats` | yes | Feedback counts by label and language. |
| GET | `/v1/feedback/export` | yes | Recent feedback rows for calibration and HITL analysis. |
| GET | `/v1/calibration/report` | yes | Latest pipeline-demo calibration report. |
| GET | `/v1/calibration/content` | yes | Held-out content-classifier calibration report. |
| GET | `/v1/calibration/fusion` | yes | Group-held-out fusion calibration report. |
| GET | `/v1/retrieval/report` | yes | Encoder-comparison retrieval report. |
| GET | `/v1/review/queue` | yes | Uncertainty-ranked analyst review queue. |
| GET | `/v1/coverage` | yes | Per-language coverage, probe recall, and KB size. |

Example:

```bash
curl -s http://localhost:8000/v1/check \
  -H "Content-Type: application/json" \
  -H "X-API-Key: demo-key-2026" \
  -d '{"text":"A viral post claims the RBI has demonetised 2000 rupee notes."}'
```

## Analyst review loop

Open `/review` after starting the API. The page loads `/v1/stories/top`, shows the machine verdict and source evidence, and records an analyst label, confidence, comment, and time. Feedback is stored in the `feedback` table (or the in-memory fallback when Postgres is unavailable) and can be exported for calibration:

```bash
curl -s http://localhost:8000/v1/feedback/export?limit=1000 \
  -H "X-API-Key: demo-key-2026"
```

The feedback loop is the data-collection surface for calibration and human-in-the-loop evaluation; it does not change the verdict path.

## Browser extension

The extension is Manifest V3, dependency-free, and needs no build step.

1. Start the API.
2. Open `chrome://extensions` (or `edge://extensions`, `brave://extensions`) and enable **Developer mode**.
3. Choose **Load unpacked** and select the `extension/` directory.
4. If the API is not on `http://localhost:8000`, open the extension **Options**, set the address and key, and press **Test connection**.

Selected text is sent only to the configured NetSentry server. The API address and key are kept in `chrome.storage.sync`; verdict text is rendered with `textContent` inside a closed shadow root.

Run the extension unit tests with:

```bash
node --test extension/tests/*.test.mjs
```

## Tests

```bash
python -m pytest tests/ -q
python -m pytest tests/smoke/ -q
```

The tracked suite contains the original 499 tests plus the feedback, calibration, and review-page contract tests. The suite runs without network access: external services are mocked and embeddings are replaced with deterministic vectors. CI enforces six gates on every push to `main` or `dev` and every pull request:

| Job | Check |
|---|---|
| `lint` | ruff, ruleset in `pyproject.toml` |
| `syntax` | `compileall` over every application module |
| `security` | bandit at medium severity and above |
| `frontend` | Node syntax check plus the static DOM, asset, and accessibility contract tests |
| `test` | full pytest suite on Python 3.11 and 3.12 with a 60% coverage gate |
| `docker` | image build, Compose validation, and baked-in asset checks |

## Performance

Warm `/v1/check` on the CPU demo with retrieval disabled, 20 sequential requests: **34.8 ms mean, 42.1 ms p95, 28.7 requests/s**. The first request includes the embedding-model load.

```bash
python scripts/benchmark_latency.py --base-url http://localhost:8000 --requests 20
```

## Research and evaluation

`ml/` contains the temporal-graph research path: PHEME loading, early-window truncation, leave-one-event-out splits, a TGN encoder, virality heads, and evaluation metrics. The committed files under `data/processed/` are the benchmark outputs for the baseline, temporal, content-classifier, and virality experiments.

The PHEME archive is not distributed with this repository. To rebuild the cache, place the dataset under `data/pheme/pheme-rnr-dataset/` and run:

```bash
python scripts/build_cache.py --dry-run
python scripts/build_cache.py
python scripts/train_baseline.py
python scripts/benchmark_temporal.py
```

Other entry points cover classifier training, coordination runs, consistency evaluation, and Phase 6 held-out construction. All generated datasets, caches, and reports stay under `data/` and are gitignored.

## Known limitations

- **Live temporal scores are heuristic.** `tgnn_score` and `virality_score` are deterministic graph features, not the research TGN. The research model is an upgrade path, not the shipped scorer.
- **The ingestion demo is a replay surface.** `/v1/ingest` is a master-key-gated evaluator tool, not a public ingestion API. Cluster state lives in process memory; restart the server to regrow the graph from zero.
- **The content classifier is English-trained.** Verdicts in Tamil, Telugu, Bengali, Marathi, Gujarati, and Punjabi carry reduced confidence and a public `coverage_warning`.
- **Source coverage is uneven.** WhatsApp has no public API, the Twitter/X API is paid, and Telegram is blocked in India. Monitors are implemented but not live.
- **External services are optional.** Without Postgres, Redis, or Qdrant the app runs degraded rather than failing.
- **The frontend uses CDN Tailwind and anime.js.** The pages are not offline-first; the API and assets are local, but styling and animations load from a CDN.

## Academic context

NetSentry was built as an academic capstone project (CPG 2026-321) at Thapar Institute of Engineering and Technology, Patiala.

## License

This project is licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE), a permissive MIT-style license that excludes Anthropic, PBC, its affiliates, personnel/agents acting on its behalf, and Anthropic-operated models and automated systems from all rights. It is source-available, not OSI-approved open source. Based on MITNC-1.0 by The Shop.

## Author

- **Author:** Arpan Goyal
- **LinkedIn:** https://www.linkedin.com/in/arpangoyal97/
- **GitHub:** https://github.com/NobleChicken97
- **Email:** arpangoyal2005@Gmail.com
