"""
Usage logging + IT Rules 2021 audit trail.
Every public API request is logged as structured JSON: timestamp, key owner,
endpoint, method, status, latency, and client IP. The trail supports the
traceability obligations of India's IT (Intermediary Guidelines and Digital
Media Ethics Code) Rules, 2021 for platforms surfacing content verdicts.

Logs go to the standard logger (JSON in production per LOG_JSON setting);
shipping to a SIEM/file sink is a deployment concern, not a code concern.
"""

from __future__ import annotations

import json
import logging
import time

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

logger = logging.getLogger("audit")


class AuditLogMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        start = time.monotonic()
        response = await call_next(request)
        latency_ms = (time.monotonic() - start) * 1000

        # Key owner is attached by the auth dependency via request.state when available
        owner = getattr(request.state, "api_key_owner", None)

        try:
            logger.info(json.dumps({
                "ts": time.time(),
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "latency_ms": round(latency_ms, 1),
                "client_ip": request.client.host if request.client else None,
                "api_key_owner": owner,
            }))
        except Exception as exc:
            # Audit logging must never break a response.
            logger.debug("audit log emission failed: %s", exc)

        return response
