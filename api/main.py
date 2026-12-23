"""
FastAPI application — the single source of truth for all consumption surfaces.
Public endpoints under /v1 (API-key auth + rate limiting + audit trail);
health endpoint unauthenticated; OpenAPI docs at /docs and /redoc.

Run: uvicorn api.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api.middleware import auth as auth_mw
from api.middleware import ratelimit as ratelimit_mw
from api.middleware.audit_log import AuditLogMiddleware
from api.routes import check as check_routes
from api.routes import calibration as calibration_routes
from api.routes import coverage as coverage_routes
from api.routes import feedback as feedback_routes
from api.routes import ingest as ingest_routes
from api.routes import retrieval as retrieval_routes
from api.routes import review as review_routes
from api.routes import stats as stats_routes
from api.routes import stories as stories_routes
from api.routes import virality as virality_routes
from config.settings import CORS_ORIGINS
from db.postgres_store import shared_store
from db.redis_cache import RedisCache

logger = logging.getLogger(__name__)

store = shared_store   # single process-wide store, shared with pipeline.py
cache = RedisCache()

FRONTEND_DIST = Path(__file__).resolve().parent.parent / "web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    await store.connect()
    await cache.connect()
    auth_mw.set_store(store)
    ratelimit_mw.set_cache(cache)
    stories_routes.set_backends(store, cache)
    review_routes.set_store(store)
    logger.info(
        "API started (postgres=%s, redis=%s)",
        "up" if store.available else "degraded",
        "up" if cache.available else "degraded",
    )
    yield
    await store.close()
    await cache.close()


app = FastAPI(
    title="India Fake News Detection API",
    description=(
        "Multilingual fake-news verdicts for India's news ecosystem. "
        "Verdicts include a coverage_warning when fact-checker coverage in the "
        "story's language is limited (e.g. Tamil, Marathi, Gujarati, Punjabi) — "
        "treat those verdicts with appropriate caution."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["X-API-Key", "Content-Type"],
)
app.add_middleware(AuditLogMiddleware)

app.include_router(stories_routes.router)
app.include_router(check_routes.router)
app.include_router(calibration_routes.router)
app.include_router(coverage_routes.router)
app.include_router(feedback_routes.router)
app.include_router(retrieval_routes.router)
app.include_router(review_routes.router)
app.include_router(stats_routes.router)
app.include_router(virality_routes.router)
app.include_router(ingest_routes.router)

if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")


@app.get("/", include_in_schema=False)
async def index():
    """Public-facing site — a pure client of the /v1/* API, no business logic."""
    return FileResponse(FRONTEND_DIST / "index.html")


@app.get("/robots.txt", include_in_schema=False)
async def robots_txt():
    """Crawler policy for the public site."""
    return FileResponse(FRONTEND_DIST / "robots.txt", media_type="text/plain")


@app.get("/evaluator", include_in_schema=False)
async def evaluator():
    """Technical/debug view — same API, full score breakdowns, reachable by URL only."""
    return FileResponse(FRONTEND_DIST / "evaluator.html")


@app.get("/monitoring", include_in_schema=False)
async def monitoring():
    """Live monitoring dashboard for feeds."""
    return FileResponse(FRONTEND_DIST / "monitoring.html")


@app.get("/review", include_in_schema=False)
async def review():
    """Analyst review queue: label machine verdicts and record feedback."""
    return FileResponse(FRONTEND_DIST / "review.html")


@app.get("/soon", include_in_schema=False)
async def soon():
    """Placeholder page for sections still in active development."""
    return FileResponse(FRONTEND_DIST / "soon.html")


@app.get("/v1/health", tags=["health"])
async def health():
    """Unauthenticated uptime / dependency status. Never leaks internals."""
    return {
        "status": "ok",
        "api_version": "v1",
        "postgres": "up" if store.available else "degraded",
        "redis": "up" if cache.available else "degraded",
    }


@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc):
    """Public API never leaks a stack trace."""
    logger.error("Unhandled error on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal error", "api_version": "v1"},
    )
