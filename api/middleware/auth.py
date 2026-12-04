"""
API-key authentication for public endpoints.
Keys are stored as SHA-256 hashes in Postgres (ApiKeyRow). A development
master key can be set via the API_MASTER_KEY env var for local testing.

Public endpoints require a valid key in the X-API-Key header.
Internal endpoints (/internal/...) additionally require tier == "partner".
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
from dataclasses import dataclass
from typing import Optional

from fastapi import Header, HTTPException, Request

from config.settings import API_KEY_HEADER

logger = logging.getLogger(__name__)

API_MASTER_KEY: Optional[str] = os.getenv("API_MASTER_KEY")


@dataclass
class ApiKeyInfo:
    key_hash: str
    owner: str
    tier: str
    rate_limit_per_minute: int


# Set by api/main.py at startup so this module never imports db directly at import time
_store = None


def set_store(store) -> None:
    global _store
    _store = store


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


async def _lookup_key(key: str) -> Optional[ApiKeyInfo]:
    """Look up an API key. Master key (env) bypasses the DB for local dev."""
    if API_MASTER_KEY and hmac.compare_digest(
        key.encode("utf-8"), API_MASTER_KEY.encode("utf-8")
    ):
        return ApiKeyInfo(
            key_hash=hash_key(key), owner="master", tier="partner",
            rate_limit_per_minute=10_000,
        )

    if _store is None or not _store.available:
        # DB down: fail CLOSED for auth (unlike rate limiting) — keys cannot
        # be verified, so unauthenticated access must not be granted.
        return None

    try:
        from db.models import ApiKeyRow
        async with _store._session_factory() as session:
            row = await session.get(ApiKeyRow, hash_key(key))
            if row is None or row.revoked:
                return None
            return ApiKeyInfo(
                key_hash=row.key_hash, owner=row.owner, tier=row.tier,
                rate_limit_per_minute=row.rate_limit_per_minute,
            )
    except Exception as exc:
        logger.warning("API key lookup failed (%s)", exc)
        return None


async def require_api_key(
    request: Request,
    x_api_key: Optional[str] = Header(None, alias=API_KEY_HEADER),
) -> ApiKeyInfo:
    """FastAPI dependency: validates the API key or raises 401."""
    if not x_api_key:
        raise HTTPException(status_code=401, detail="Missing API key (X-API-Key header)")
    info = await _lookup_key(x_api_key)
    if info is None:
        raise HTTPException(status_code=401, detail="Invalid or revoked API key")
    # AuditLogMiddleware reads this from request.state when it emits its JSON
    # line. Both Request objects share the ASGI scope's state dict, so setting
    # it here makes the authenticated owner visible in the audit trail.
    request.state.api_key_owner = info.owner
    return info


async def require_internal_key(
    request: Request,
    x_api_key: Optional[str] = Header(None, alias=API_KEY_HEADER),
) -> ApiKeyInfo:
    """FastAPI dependency for /internal/ endpoints: partner tier required."""
    info = await require_api_key(request, x_api_key)
    if info.tier != "partner":
        raise HTTPException(status_code=403, detail="Internal endpoints require partner tier")
    return info
