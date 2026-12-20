"""Read research reports without launching jobs from the trading process."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse

from src.ui.replay_dashboard import get_replay_status
from src.ui.v2.auth import require_auth

router = APIRouter()
INVESTMENT_REPORT = Path("/research-status/investment.json")
INVESTMENT_DIGEST = "a1a3fe7e2a7d6b0e425b6fd5bf8426aff74250168404dfef8d23cb566da5a86e"


def investment_report():
    """Only serve the aggregate snapshot reviewed with this release."""
    try:
        if INVESTMENT_REPORT.is_symlink() or not INVESTMENT_REPORT.is_file():
            return None
        with INVESTMENT_REPORT.open("rb") as stream:
            raw = stream.read(1_000_001)
        if len(raw) > 1_000_000 or sha256(raw).hexdigest() != INVESTMENT_DIGEST:
            return None
        return json.loads(raw)
    except (OSError, ValueError):
        return None


@router.get("/investment", response_class=HTMLResponse)
async def investment_page(request: Request):
    redirect = require_auth(request)
    if redirect is not None:
        return redirect
    from src.ui.v2.app import get_templates
    return get_templates().TemplateResponse(
        request, "investment.html", {"report": investment_report(), "standalone": False},
    )


def _status_payload() -> Dict[str, Any]:
    try:
        from src.data import database as db
        with db.get_connection(for_read=True) as conn:
            try:
                rows = conn.execute(
                    """
                    SELECT address AS trader_address,
                           active_periods AS trade_count,
                           profitable_pct / 100.0 AS win_rate,
                           total_penalised_pnl AS total_pnl,
                           evaluated_at AS completed_at
                    FROM backtest_results
                    WHERE timeframe = '1d'
                    ORDER BY evaluated_at DESC
                    LIMIT 25
                    """
                ).fetchall()
                recent_results = [dict(r) for r in rows]
            except Exception:
                recent_results = []
    except Exception:
        recent_results = []
    return {
        "running": False,
        "started_at": None,
        "elapsed_s": None,
        "last_result": None,
        "last_error": None,
        "progress": {"phase": "idle"},
        "recent_results": recent_results,
    }


@router.get("/api/backtest/status", response_class=JSONResponse)
async def backtest_status(request: Request):
    redirect = require_auth(request)
    if redirect is not None:
        return JSONResponse({"error": "auth_required"}, status_code=401)
    return JSONResponse(_status_payload())


@router.post("/api/backtest/run")
async def backtest_run():
    return JSONResponse({"error": "isolated_research_worker_required"}, status_code=409)


@router.get("/api/replay/status", response_class=JSONResponse)
async def replay_status(request: Request):
    redirect = require_auth(request)
    if redirect is not None:
        return JSONResponse({"error": "auth_required"}, status_code=401)
    return JSONResponse(get_replay_status())


@router.get("/api/auto-backtest/status", response_class=JSONResponse)
async def auto_backtest_status(request: Request):
    redirect = require_auth(request)
    if redirect is not None:
        return JSONResponse({"error": "auth_required"}, status_code=401)
    from src.learning.auto_backtest_loop import get_auto_backtest_status

    return JSONResponse(get_auto_backtest_status())


@router.post("/api/replay/run")
async def replay_run():
    return JSONResponse({"error": "isolated_research_worker_required"}, status_code=409)


@router.get("/backtest", response_class=HTMLResponse)
async def backtest_page(request: Request):
    redirect = require_auth(request)
    if redirect is not None:
        return redirect
    from src.ui.v2.app import get_templates
    return get_templates().TemplateResponse(
        request,
        "backtest.html",
        {"title": "Backtest", "data": _status_payload()},
    )
