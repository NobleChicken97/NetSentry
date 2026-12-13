"""Retrieval monitoring: expose the encoder-comparison report.

The report is produced by ``scripts/evaluate_retrieval.py``. It is a monitoring
surface only; the shipped encoder and Qdrant collection are unchanged.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from api.middleware.ratelimit import rate_limited_key

router = APIRouter(prefix="/v1/retrieval", tags=["retrieval"])

REPORT_PATH = Path(
    os.getenv("RETRIEVAL_REPORT_PATH", "data/processed/retrieval_report.json")
)


@router.get("/report")
async def retrieval_report(key=Depends(rate_limited_key)):
    """Return the latest encoder-comparison report, or 404 if none exists."""
    if not REPORT_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="No retrieval report available; run scripts/evaluate_retrieval.py",
        )
    try:
        return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Retrieval report unreadable") from exc
