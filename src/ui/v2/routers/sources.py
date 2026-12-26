"""Sources page: how good each source of ideas has been, and how far the bot trusts it.

It joins ``AgentScorer.get_scorecard()`` (results and trust), the ``CalibrationTracker`` (how sure ideas were against
how often they won) and the wallets' own closed trades.
"""
from __future__ import annotations

import logging
import sqlite3
import time
from typing import Any, Dict

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse

import config
from src.analysis.signal_ic import compute_source_ic, load_records
from src.learning.forward_edge import subbook_edge_table
from src.signals.calibration import decompose_calibration_key
from src.ui.v2.auth import require_auth, verify_cookie
from src.ui.v2.cache import get_ttl, invalidate
from src.ui.v2.refusal_report import source_name
from src.ui.v2.state import get_components

logger = logging.getLogger(__name__)

router = APIRouter()


SCORES = ("rank", "status", "completed_trades", "win_rate", "weighted_accuracy", "dynamic_weight", "sharpe",
          "avg_return", "recent_pnl", "total_pnl", "last_trade_at")
STATES = {"active": ("Trusted", "good"), "warmup": ("New", "neutral"), "degraded": ("Held back", "warn"),
          "paused": ("Paused", "bad")}
HELPS = {"predictive": ("Yes", "good"), "noise": ("No", "warn"), "negative": ("The opposite", "bad"),
         "flat": ("Always equally sure", "neutral"), "insufficient": ("Too few trades", "neutral")}
WALLET_ROWS = 10    # The best and the worst records


def _calibration_of(source: str, stats: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """The tracker counts by source, side and market phase.  This is the source as a whole."""
    parts = [row for key, row in stats.items() if key != "global" and decompose_calibration_key(key)[0] == source]
    samples = sum(row["total_records"] for row in parts)

    def average(name):
        rows = [row for row in parts if row[name] is not None]
        weight = sum(row["total_records"] for row in rows)
        return sum(row[name] * row["total_records"] for row in rows) / weight if weight else None

    return {"samples": samples or None, "ece": average("ece"), "brier": average("brier"),
            "quarantined": sum(row["quarantined"] for row in parts), "subkeys": len(parts)}


def _build_summary_payload() -> Dict[str, Any]:
    bot = get_components()
    if bot.agent_scorer is None:
        return {"available": False, "rows": [], "totals": {}}
    stats = bot.calibration.get_all_stats() if bot.calibration else {}
    rows, totals = [], dict.fromkeys(("active", "warmup", "degraded", "paused"), 0)
    for entry in bot.agent_scorer.get_scorecard():
        source, status = entry["source_key"], entry["status"]
        name, which = source_name(source)
        rows.append({**{key: entry.get(key) for key in SCORES}, "source": source, "name": name, "which": which,
                     "state": STATES.get(status, (status, "neutral")), "calibration": _calibration_of(source, stats)})
        totals[status] = totals.get(status, 0) + 1
    rows.sort(key=lambda row: -row["completed_trades"])
    return {"available": True, "rows": rows, "totals": totals}


def _summary_payload() -> Dict[str, Any]:
    bot = get_components()
    return get_ttl(("sources_summary", id(bot.agent_scorer), id(bot.calibration)), 10, _build_summary_payload)


def _build_microstructure_payload() -> Dict[str, Any]:
    """Two checks that the bot could also use for its decisions, each behind a switch: whether a source that is surer
    earns more, and how often a followed wallet wins with a coin and side."""
    path = str(config.DB_PATH)
    try:
        prediction = compute_source_ic(load_records(path), min_n=config.MICROSTRUCTURE_IC_MIN_N)
    except sqlite3.Error as exc:
        logger.debug("The records of the sources cannot be read: %s", exc)
        return {"available": False, "ic": [], "subbook": []}
    return {
        "available": True,
        "ic": sorted(({"source": source, **row} for source, row in prediction.items()), key=lambda row: -(row["ic"] or -9)),
        "ic_min_n": config.MICROSTRUCTURE_IC_MIN_N, "ic_flag_on": config.MICROSTRUCTURE_IC_WEIGHT_ENABLED,
        "subbook": subbook_edge_table(path, time.time() * 1000, min_samples=config.COPY_SUBBOOK_MIN_SAMPLES, limit=100_000),
        "subbook_min_samples": config.COPY_SUBBOOK_MIN_SAMPLES, "subbook_flag_on": config.COPY_SUBBOOK_EDGE_ENABLED,
    }


def _microstructure_payload() -> Dict[str, Any]:
    return get_ttl(("sources_microstructure", str(config.DB_PATH)), 30, _build_microstructure_payload)


@router.get("/api/sources", response_class=JSONResponse)
async def sources_data(request: Request):
    redirect = require_auth(request)
    if redirect is not None:
        return JSONResponse({"error": "auth_required"}, status_code=401)
    return JSONResponse(_summary_payload())


@router.get("/api/sources/microstructure", response_class=JSONResponse)
async def sources_microstructure(request: Request):
    redirect = require_auth(request)
    if redirect is not None:
        return JSONResponse({"error": "auth_required"}, status_code=401)
    return JSONResponse(_microstructure_payload())


@router.post("/api/sources/clear_quarantine")
async def clear_quarantine(
    request: Request,
    key: str = Form(...),
    audit_reason: str = Form(""),
):
    """Forget the outcomes of one source, side and market phase that is blocked for being far too sure.

    It starts to learn again from nothing.  The reason goes to the log.
    """
    if not verify_cookie(request):
        return JSONResponse({"error": "auth_required"}, status_code=401)
    composed = (key or "").strip()
    if not composed:
        return JSONResponse({"error": "key_required"}, status_code=400)
    reason = (audit_reason or "").strip()
    if len(reason) < 4:
        return JSONResponse(
            {"error": "audit_reason_required",
             "message": "Provide a short note (4+ chars) for the audit log."},
            status_code=400,
        )
    cal = get_components().calibration
    if cal is None:
        return JSONResponse({"error": "calibration_unavailable"}, status_code=503)
    try:
        result = cal.operator_clear_quarantine(composed, audit_reason=reason)
    except AttributeError:
        return JSONResponse({"error": "operator_clear_unsupported"}, status_code=501)
    except Exception as exc:
        logger.error("clear_quarantine failed: %s", exc, exc_info=True)
        return JSONResponse({"error": "clear_failed", "message": str(exc)}, status_code=500)
    # Push to WS so the audit feed updates live.
    try:
        from src.ui.v2.events import publish_event
        publish_event("calibration", transition="quarantine_cleared", key=composed, reason=reason)
    except Exception:
        pass
    invalidate("sources_summary")
    invalidate("calibration_summary")
    return JSONResponse({"ok": True, "result": result})


@router.get("/sources", response_class=HTMLResponse)
def sources_page(request: Request):
    redirect = require_auth(request)
    if redirect is not None:
        return redirect
    from src.ui.v2.app import get_templates
    page = {"title": "Sources", "data": _summary_payload()}
    if request.query_params.get("fragment") == "summary":
        return get_templates().TemplateResponse(request, "partials/sources_summary.html", page)
    checks = _microstructure_payload()
    wallets = checks["subbook"]
    return get_templates().TemplateResponse(request, "sources.html", {
        **page, "checks": checks, "helps": {row["source"]: HELPS[row["verdict"]] for row in checks["ic"]},
        "wallets": wallets[:WALLET_ROWS] + wallets[WALLET_ROWS:][-WALLET_ROWS:], "wallet_records": len(wallets)})
