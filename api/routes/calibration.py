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
CONTENT_REPORT_PATH = Path(
    os.getenv(
        "CONTENT_CALIBRATION_REPORT_PATH",
        "data/processed/content_calibration_report.json",
    )
)
FUSION_REPORT_PATH = Path(
    os.getenv(
        "FUSION_CALIBRATION_REPORT_PATH",
        "data/processed/fusion_calibration_report.json",
    )
)


def _read_report(path: Path, missing_detail: str) -> dict:
    if not path.exists():
        raise HTTPException(status_code=404, detail=missing_detail)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Calibration report unreadable") from exc


@router.get("/report")
async def calibration_report(key=Depends(rate_limited_key)):
    """Return the latest pipeline-demo calibration report, or 404 if none has been fitted."""
    return _read_report(
        REPORT_PATH,
        "No calibration report available; run scripts/fit_calibrator.py",
    )


@router.get("/content")
async def content_calibration_report(key=Depends(rate_limited_key)):
    """Return the held-out content-classifier calibration report, or 404."""
    return _read_report(
        CONTENT_REPORT_PATH,
        "No content calibration report; run scripts/evaluate_content_calibration.py",
    )


@router.get("/fusion")
async def fusion_calibration_report(key=Depends(rate_limited_key)):
    """Return the group-held-out fusion calibration report, or 404."""
    return _read_report(
        FUSION_REPORT_PATH,
        "No fusion calibration report; run scripts/evaluate_fusion_calibration.py",
    )
