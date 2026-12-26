"""Confidence check: how sure the ideas were, against how often they won.

The bot corrects every idea's confidence with these numbers (``CalibrationTracker``), so an idea that says 60% counts
as much as such ideas have really won.
"""
from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse

from src.signals.calibration import decompose_calibration_key
from src.ui.v2.auth import require_auth
from src.ui.v2.cache import get_ttl
from src.ui.v2.refusal_report import source_name
from src.ui.v2.state import get_components

router = APIRouter()


def _summary_payload(cal) -> Dict[str, Any]:
    stats = cal.get_all_stats()
    overall = stats.pop("global", {"total_records": 0, "ece": None, "brier": None})
    rows = []
    for key, row in stats.items():
        source, side, regime = decompose_calibration_key(key)
        name, which = source_name(source)
        rows.append({"key": key, "source": source, "name": name, "which": which, "side": side, "regime": regime,
                     "samples": row["total_records"], "ece": row["ece"], "brier": row["brier"],
                     "quality": row["calibration_quality"], "quarantined": row["quarantined"]})
    rows.sort(key=lambda row: (not row["quarantined"], -row["samples"]))
    return {
        "global": {"ece": overall["ece"], "brier": overall["brier"], "samples": overall["total_records"],
                   "live_paused": cal.is_live_paused(), "n_sources": len(rows),
                   "n_quarantined": sum(row["quarantined"] for row in rows),
                   "thresholds": {name: getattr(cal, name) for name in ("quarantine_ece", "quarantine_min_samples", "min_outcomes")}},
        "sources": rows,
        "curve": [row for row in cal.get_calibration_curve("global") if row["count"] > 0],
    }


def _summary() -> Dict[str, Any] | None:
    cal = get_components().calibration
    return cal and get_ttl(("calibration_summary", id(cal)), 10, lambda: _summary_payload(cal))


@router.get("/api/calibration", response_class=JSONResponse)
def calibration_data(request: Request):
    if require_auth(request) is not None:
        return JSONResponse({"error": "auth_required"}, status_code=401)
    return JSONResponse(_summary() or {"error": "calibration_unavailable"}, status_code=200 if get_components().calibration else 503)


@router.get("/calibration", response_class=HTMLResponse)
def calibration_page(request: Request):
    redirect = require_auth(request)
    if redirect is not None:
        return redirect
    from src.ui.v2.app import get_templates
    template = "partials/calibration_summary.html" if request.query_params.get("fragment") == "summary" else "calibration.html"
    return get_templates().TemplateResponse(request, template, {"title": "Confidence check", "data": _summary()})
