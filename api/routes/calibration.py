"""Calibration monitoring: expose the latest held-out calibration report.

The report is produced by ``scripts/fit_calibrator.py``. It is a monitoring
surface, not a verdict path: the public /v1/check response is unchanged.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from api.middleware.ratelimit import rate_limited_key

router = APIRouter(prefix="/v1/calibration", tags=["calibration"])

REPORT_PATH = Path(
    os.getenv("CALIBRATION_REPORT_PATH", "data/processed/calibration_report.json")
)


@router.get("/report")
async def calibration_report(key=Depends(rate_limited_key)):
    """Return the latest calibration report, or 404 if none has been fitted."""
    if not REPORT_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="No calibration report available; run scripts/fit_calibrator.py",
        )
    try:
        return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Calibration report unreadable") from exc
