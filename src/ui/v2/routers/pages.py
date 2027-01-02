"""The pages that need little more than a query and a template: overview, status, trades, research, settings."""
from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import config

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from starlette.concurrency import run_in_threadpool

from src.data.decision_coverage import read_report as decision_coverage_report
from src.signals.moments import LEAST, table
from src.trading import coin_dip_buyer, index_dip_buyer, joint_account, polymarket_rewards
from src.ui.v2 import coin_dip_page, crash_page, dip_page, joint_page, parts, refusal_report
from src.ui.v2.auth import require_auth, verify_cookie
from src.ui.v2.cache import get_ttl
from src.ui.v2.copy_risk_progress import read_progress
from src.ui.v2.desk import STOCK_LABELS, host_status, snapshot
from src.ui.v2.events import get_recent_events
from src.ui.v2.trade_quality import quality
from src.ui.v2.trade_review import detail, review

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/", response_class=HTMLResponse)
async def index(request: Request, hours: int = Query(default=24)):
    redirect = require_auth(request)
    if redirect is not None:
        return redirect
    from src.ui.v2.app import get_templates
    hours = 168 if hours == 168 else 24
    desk = await run_in_threadpool(get_ttl, ("desk", hours), 15, lambda: snapshot(hours))
    ideas = await run_in_threadpool(get_ttl, ("refusals", hours), 15, lambda: refusal_report.report(hours))
    crash = await run_in_threadpool(get_ttl, "crash-buyer", 15, crash_page.snapshot)
    return get_templates().TemplateResponse(request, "dashboard.html", {
        "title": "Overview", "desk": desk, "ideas": ideas, "crash": crash,
        "dips": await _dips(request), "coins": await _coin_dips(request), "joint": await _joint(request)})


@router.get("/running", response_class=HTMLResponse)
async def running(request: Request):
    if not verify_cookie(request):
        return RedirectResponse("/login", status_code=303)
    from src.ui.v2.app import get_templates
    report = await run_in_threadpool(get_ttl, "running", 15, parts.snapshot)
    return get_templates().TemplateResponse(request, "running.html", {"title": "What's running", "report": report})


@router.get("/refusals", response_class=HTMLResponse)
async def refusals(request: Request, hours: int = 24):
    if not verify_cookie(request):
        return RedirectResponse("/login", status_code=303)
    from src.ui.v2.app import get_templates
    hours = hours if hours in dict(refusal_report.WINDOWS) else 24
    report = await run_in_threadpool(get_ttl, ("refusals", hours), 15, lambda: refusal_report.report(hours))
    return get_templates().TemplateResponse(request, "refusals.html", {
        "title": "Why ideas are refused", "report": report, "windows": refusal_report.WINDOWS,
        "cycle_minutes": round(config.TRADING_CYCLE_INTERVAL / 60),
        "least": LEAST if config.FIREWALL_MOMENT_RULE_ENABLED else None, "good": table()["good"]})


@router.get("/joint-account", response_class=HTMLResponse)
async def joint(request: Request):
    if not verify_cookie(request):
        return RedirectResponse("/login", status_code=303)
    from src.ui.v2.app import get_templates
    return get_templates().TemplateResponse(request, "joint_account.html", {"title": "Joint account", "report": await _joint(request)})


async def _joint(request: Request) -> dict:
    path = joint_account.path_for() if request.app.state.restored_ledger is None else None
    return await run_in_threadpool(get_ttl, ("joint-account", path), 15, lambda: joint_page.snapshot(path))


@router.get("/crash-buyer", response_class=HTMLResponse)
async def crash_buyer(request: Request):
    if not verify_cookie(request):
        return RedirectResponse("/login", status_code=303)
    from src.ui.v2.app import get_templates
    report = await run_in_threadpool(get_ttl, "crash-buyer", 15, crash_page.snapshot)
    return get_templates().TemplateResponse(request, "crash_buyer.html", {"title": "Crash buyer", "report": report})


@router.get("/index-dip-buyer", response_class=HTMLResponse)
async def index_dips(request: Request):
    if not verify_cookie(request):
        return RedirectResponse("/login", status_code=303)
    from src.ui.v2.app import get_templates
    return get_templates().TemplateResponse(request, "index_dip_buyer.html", {"title": "Index dip buyer", "report": await _dips(request)})


async def _dips(request: Request) -> dict:
    path = index_dip_buyer.path_for() if request.app.state.restored_ledger is None else None
    return await run_in_threadpool(get_ttl, ("index-dip-buyer", path), 15, lambda: dip_page.snapshot(path))


@router.get("/coin-dip-buyer", response_class=HTMLResponse)
async def coin_dips(request: Request):
    if not verify_cookie(request):
        return RedirectResponse("/login", status_code=303)
    from src.ui.v2.app import get_templates
    return get_templates().TemplateResponse(request, "coin_dip_buyer.html", {"title": "Coin dip buyer", "report": await _coin_dips(request)})


async def _coin_dips(request: Request) -> dict:
    path = coin_dip_buyer.path_for() if request.app.state.restored_ledger is None else None
    return await run_in_threadpool(get_ttl, ("coin-dip-buyer", path), 15, lambda: coin_dip_page.snapshot(path))


@router.get("/settings", response_class=HTMLResponse)
async def settings(request: Request):
    if not verify_cookie(request):
        return RedirectResponse("/login", status_code=303)
    from src.ui.v2.app import get_templates
    desk = await run_in_threadpool(get_ttl, ("desk", 24), 15, snapshot)
    return get_templates().TemplateResponse(request, "settings.html", {"title": "Settings", "desk": desk})


@router.get("/stock-pilot", response_class=HTMLResponse)
async def stock_pilot(request: Request):
    if not verify_cookie(request):
        return RedirectResponse("/login", status_code=303)
    from src.ui.v2.app import get_templates
    desk = await run_in_threadpool(get_ttl, ("desk", 24), 15, snapshot)
    return get_templates().TemplateResponse(
        request, "stock_pilot.html", {"title": "Stock Pilot", "desk": desk, "labels": STOCK_LABELS},
    )


@router.get("/reward-offers", response_class=HTMLResponse)
async def reward_offers(request: Request):
    if not verify_cookie(request):
        return RedirectResponse("/login", status_code=303)
    from src.ui.v2.app import get_templates
    path = polymarket_rewards.path_for() if request.app.state.restored_ledger is None else None
    report = await run_in_threadpool(get_ttl, ("reward-offers", path), 15, lambda: _reward_report(path))
    return get_templates().TemplateResponse(request, "reward_offers.html", {"title": "Reward Offers", "report": report})


def _reward_report(path: Path | None) -> dict | None:
    def utc(ms: int, shape: str = "%Y-%m-%d %H:%M") -> str:
        return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime(shape)

    try:
        report = polymarket_rewards.status(path) if path and path.exists() else None
    except sqlite3.Error:
        logger.warning("Reward offers: the account file could not be read", exc_info=True)
        report = None
    if report:
        report["started"] = utc(report["started_ms"], "%Y-%m-%d")
        for trade in report["trades"]:
            trade["opened"], trade["closed"] = utc(trade["opened_ms"]), trade["closed_ms"] and utc(trade["closed_ms"])
        for day in report["days"]:
            day["date"] = utc(day["day"] * polymarket_rewards.DAY_MS, "%Y-%m-%d")
    return report


@router.get("/trades", response_class=HTMLResponse)
async def trades(request: Request, days: int = 7, group: str = "source", scope: str = "all", period: str = "rolling"):
    if not verify_cookie(request):
        return RedirectResponse("/login", status_code=303)
    from src.ui.v2.app import get_templates
    days = days if days in (1, 7, 30) else 7
    group = group if group in ("source", "asset", "side", "route") else "source"
    scope = "copy" if scope == "copy" else "all"
    period = "week" if period == "week" else "rolling"
    ledger = request.app.state.restored_ledger
    read = {"path": ledger, "immutable": True} if ledger is not None else {}
    report = await run_in_threadpool(
        get_ttl, ("trade-review", days, group, scope, period, ledger), 20,
        lambda: review(days, group, scope, period=period, **read),
    )
    return get_templates().TemplateResponse(request, "trade_review.html", {"title": "Trade review", "report": report})


@router.get("/trades/{trade_id}", response_class=HTMLResponse)
async def trade_details(request: Request, trade_id: int):
    if not verify_cookie(request):
        return RedirectResponse("/login", status_code=303)
    from src.ui.v2.app import get_templates
    try:
        ledger = request.app.state.restored_ledger
        read = {"path": ledger, "immutable": True} if ledger is not None else {}
        trade = await run_in_threadpool(detail, trade_id, **read)
    except sqlite3.Error:
        raise HTTPException(503, "Paper trade ledger unavailable") from None
    if not trade:
        raise HTTPException(404, "Paper trade not found")
    return get_templates().TemplateResponse(request, "trade_details.html", {"title": f"Trade {trade_id}", "trade": trade})


@router.get("/research", response_class=HTMLResponse)
async def research(request: Request):
    if not verify_cookie(request):
        return RedirectResponse("/login", status_code=303)
    from src.ui.v2.app import get_templates
    from src.learning.strategy_evidence import scorecard
    from src.learning.promotion_review import review
    host = await run_in_threadpool(host_status, Path(config.DB_PATH).with_name("dashboard_ops.json"), datetime.now(timezone.utc))
    evidence = await run_in_threadpool(get_ttl, "strategy-evidence", 30,
                                       lambda: scorecard(config.DB_PATH, now=datetime.now(timezone.utc)))
    return get_templates().TemplateResponse(request, "research.html", {
        "title": "Research", "study": host.get("absorption"), "weekly": host.get("weekly"), "evidence": evidence,
        "forward_shadow": host.get("forward_shadow"), "stock_forward": host.get("stock_forward"),
        "copy_forward": host.get("copy_forward"), "stock_forward_backup": host.get("stock_forward_backup"),
        "funding_health": host.get("paper_funding"),
        "funding_worker": (host.get("jobs") or {}).get("paper_funding") or {},
        "promotion_review": review(evidence, host),
        "investment": host.get("investment"),
    })


@router.get("/decision-coverage", response_class=HTMLResponse)
async def decision_coverage(request: Request):
    if not verify_cookie(request):
        return RedirectResponse("/login", status_code=303)
    from src.ui.v2.app import get_templates
    report = await run_in_threadpool(get_ttl, "decision-coverage", 10, decision_coverage_report)
    return get_templates().TemplateResponse(request, "coverage.html", {"title": "Decision Coverage", "report": report})


@router.get("/research/experiments", response_class=HTMLResponse)
async def research_experiments(request: Request):
    if not verify_cookie(request):
        return RedirectResponse("/login", status_code=303)
    from src.learning.research_trials import recent
    from src.ui.v2.app import get_templates

    ledger = Path(config.DB_PATH).with_suffix(".research.sqlite3")
    report = {"available":False,"trials":[],"rejected_proposals":[]}
    copy_risk = {}
    if request.app.state.restored_ledger is None:
        report = await run_in_threadpool(recent, ledger)
        copy_risk = await run_in_threadpool(read_progress,datetime.now(timezone.utc))
    return get_templates().TemplateResponse(request, "research_experiments.html",
                                             {"title":"Research Ledger","report":report,"copy_risk":copy_risk})


@router.get("/trade-quality", response_class=HTMLResponse)
async def trade_quality(request: Request):
    if not verify_cookie(request):
        return RedirectResponse("/login", status_code=303)
    from src.ui.v2.app import get_templates
    ledger = request.app.state.restored_ledger
    path = Path(config.DB_PATH)
    report = await run_in_threadpool(get_ttl, ("trade-quality", path, ledger), 30,
                                    lambda: quality(path, restored=ledger))
    return get_templates().TemplateResponse(request, "trade_quality.html", {
        "title": "Trade Quality", "report": report, "stock_labels": STOCK_LABELS,
    })


@router.get("/api/events/recent", response_class=JSONResponse)
async def recent_events(request: Request, limit: int = 100):
    redirect = require_auth(request)
    if redirect is not None:
        return JSONResponse({"error": "auth_required"}, status_code=401)
    events = get_recent_events(limit=limit)
    return JSONResponse({"events": events, "count": len(events)})
