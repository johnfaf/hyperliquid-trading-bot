"""Every single decision of the bot, and what it knew when it made it."""
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from src.data import database as db, decision_journal, refusals
from src.notifications.telegram_bot import stop_log_folder
from src.ui.v2.auth import verify_cookie
from src.ui.v2.cache import get_ttl
from src.ui.v2.refusal_report import source_name

log = logging.getLogger(__name__)
router = APIRouter()

SHOWN, LOOK_AT = 200, 20_000
OUTCOMES = {"trades": "Became trades", "refused": "Refused", "open": "Not decided"}
BADGES = {"trades": ("Trade", "good"), "refused": ("Refused", "neutral"), "open": ("Not decided", "neutral")}
PHASES = {
    "trending_up": "Rising", "trending_down": "Falling", "ranging": "Without direction", "volatile": "Wild",
    "low_liquidity": "Hardly traded", "unknown": "Unknown",
    "bullish": "Rising", "neutral": "Without direction", "crash": "Crash",
}
STEPS = {
    "candidate": "The idea arrived", "candidate_pool": "Compared with the other ideas",
    "firewall_prescreen": "First check", "firewall_execution": "Last check", "llm_filter": "Second look",
    "paper_execution": "Paper trade", "paper_open": "Paper trade", "copy_execution_observation_v1": "Copied wallet looked at",
}


def _dict(raw):
    try:
        found = raw if isinstance(raw, dict) else json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _words(name):
    text = str(name or "").replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def _time(raw):
    return raw.isoformat() if hasattr(raw, "isoformat") else str(raw or "")   # PostgreSQL answers with a date.


def _outcome(row):
    return "trades" if decision_journal.became_trade(row) else "refused" if decision_journal.refusal_reason(row) else "open"


def _row(row):
    """What the list shows of one decision."""
    reason, at = decision_journal.refusal_reason(row), _time(row["created_at"])
    name, which = source_name(row["source_key"] or row["source"] or "unknown")
    return {
        "id": row["decision_id"], "at": at[:19].replace("T", " "), "created_at": at,
        "coin": row["coin"], "side": str(row["side"] or "").lower(), "source": name, "which": which,
        "sure": row["raw_confidence"] if row["calibrated_confidence"] is None else row["calibrated_confidence"],
        "outcome": BADGES[_outcome(row)],
        "trade": row["paper_trade_id"], "reason": reason, "rule": refusals.explain(reason).title if reason else "",
    }


def _decisions(what="", source="", coin="", before="", limit=SHOWN):
    """The latest decisions that fit, and how many of those looked at do."""
    with db.get_connection(for_read=True) as conn:
        rows = [dict(row) for row in conn.execute(f"""
            SELECT decision_id, created_at, coin, side, source, source_key, raw_confidence, calibrated_confidence,
                   final_status, firewall_decision, rejection_reason, paper_trade_id
            FROM decision_snapshots {"WHERE created_at < ?" if before else ""} ORDER BY created_at DESC LIMIT ?
        """, [*([before] if before else []), LOOK_AT]).fetchall()]
    names = [name for name, _ in Counter(row["source"] or "unknown" for row in rows).most_common()]
    fits = [row for row in rows if source.lower() in ("", str(row["source"] or "unknown").lower())
            and coin.lower() in ("", str(row["coin"] or "").lower()) and what in ("", _outcome(row))]
    return {"available": True, "looked_at": len(rows), "count": len(fits), "rows": [_row(row) for row in fits[:max(1, min(limit, 500))]],
            "sources": [(name, source_name(name)[0]) for name in names]}


def _payload(what="", source="", coin="", before="", limit=SHOWN):
    filters = {"what": what if what in OUTCOMES else "", "source": source.strip()[:80], "coin": coin.strip()[:20],
               "before": before.strip()[:40]}
    try:
        found = _decisions(**filters, limit=limit)
    except Exception as exc:
        log.warning("The decisions cannot be read: %s", exc)
        found = {"available": False, "looked_at": 0, "count": 0, "rows": [], "sources": []}
    return {"filters": filters, **found, "stops": _stops()}


def _stops(days=30):
    """When real orders were stopped or allowed again.  A paper bot never writes this."""
    found, today, folder = [], datetime.now(timezone.utc).date(), stop_log_folder()
    for day in range(days):
        try:
            lines = (folder / f"{today - timedelta(days=day):%Y%m%d}.jsonl").read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        found += [entry for line in lines if (entry := _dict(line))]
    found.sort(key=lambda entry: str(entry.get("timestamp_utc") or ""), reverse=True)
    return [{"at": str(entry.get("timestamp_utc") or "")[:19].replace("T", " "),
             "allowed": entry.get("event") == "kill_switch_cleared",
             "why": entry.get("audit_reason") or entry.get("reason") or entry.get("previous_reason") or ""}
            for entry in found[:50]]


def _number(raw):
    return raw if isinstance(raw, (int, float)) and not isinstance(raw, bool) else None


def _decision(decision_id):
    """One decision with the idea, the market at that moment, the plan and every step."""
    with db.get_connection(for_read=True) as conn:
        row = conn.execute("SELECT * FROM decision_snapshots WHERE decision_id = ?", (decision_id,)).fetchone()
        if not row:
            return None
        row = dict(row)
        try:
            steps = [dict(step) for step in conn.execute("""
                SELECT created_at, stage, status, reason FROM decision_stage_events
                WHERE decision_id = ? ORDER BY created_at, event_id LIMIT 60
            """, (decision_id,)).fetchall()]
        except Exception:   # The table is younger than the first decisions.
            steps = []
    meta, idea, market = _dict(row["metadata"]), _dict(row["raw_signal"]), _dict(row["regime"])
    why, read, expected = _dict(meta.get("why_entered")), _dict(meta.get("market_read")), _dict(meta.get("ev_breakdown"))
    coin = _dict(read.get("coin_regime")) or _dict(meta.get("market_side_alignment"))
    policy = _dict(_dict(meta.get("risk_and_sizing")).get("risk_policy"))
    shown = _row(row)
    refusal = refusals.explain(shown["reason"]) if shown["reason"] else None
    return {
        **shown, "raw_sure": row["raw_confidence"], "refusal": refusal and refusal._asdict(),
        "says": why.get("signal_reason") or idea.get("reason"), "kind": _words(row["strategy_type"]),
        "volume": idea.get("volume_confirmed"), "options": idea.get("options_flow_aligned"),
        "phase": PHASES.get(coin.get("regime"), _words(coin.get("regime"))), "phase_sure": _number(coin.get("confidence")),
        "market": PHASES.get(read.get("overall_regime"), _words(read.get("overall_regime"))),
        "forecast": PHASES.get(market.get("forecaster_regime"), _words(market.get("forecaster_regime"))),
        "forecast_sure": _number(market.get("forecaster_confidence")),
        "forecast_untaught": bool(market.get("forecaster_synthetic_warm_start")),
        "entry": _number(row["entry_price"]), "stop": _number(row["proposed_sl_price"]),
        "target": _number(row["proposed_tp_price"]), "leverage": _number(row["proposed_leverage"]),
        "size": _number(row["proposed_size_usd"]), "hours": _number(policy.get("time_limit_hours")),
        "costs": _number(expected.get("cost_bps")), "must_win": _number(expected.get("must_win")),
        "by_chance": _number(expected.get("by_chance")),
        "steps": [{"at": _time(step["created_at"])[:19].replace("T", " "), "step": STEPS.get(step["stage"], _words(step["stage"])),
                   "result": _words(step["status"]), "reason": step["reason"] or ""} for step in steps],
    }


@router.get("/api/audit", response_class=JSONResponse)
async def audit_data(request: Request, what: str = "", source: str = "", coin: str = "", before: str = "", limit: int = SHOWN):
    if not verify_cookie(request):
        return JSONResponse({"error": "auth_required"}, status_code=401)
    return JSONResponse(await run_in_threadpool(_payload, what, source, coin, before, limit))


@router.get("/api/audit/summary", response_class=JSONResponse)
async def audit_summary(request: Request, hours: float = 6.0):
    """How many ideas became trades in the last hours, and which rules refused the others."""
    if not verify_cookie(request):
        return JSONResponse({"error": "auth_required"}, status_code=401)
    return JSONResponse(await run_in_threadpool(decision_journal.summarize_recent_decisions, hours))


@router.get("/api/audit/source-pnl", response_class=JSONResponse)
async def audit_source_pnl(request: Request, days: float = 7.0):
    """What the finished trades of each source earned in the last days."""
    if not verify_cookie(request):
        return JSONResponse({"error": "auth_required"}, status_code=401)
    return JSONResponse(await run_in_threadpool(decision_journal.summarize_source_pnl, days))


@router.get("/audit", response_class=HTMLResponse)
async def audit_page(request: Request, what: str = "", source: str = "", coin: str = "", before: str = "", decision_id: Optional[str] = None):
    if not verify_cookie(request):
        return RedirectResponse("/login", status_code=303)
    if decision_id:
        return RedirectResponse(f"/audit/{decision_id}", status_code=303)
    from src.ui.v2.app import get_templates
    data = await run_in_threadpool(get_ttl, ("audit", what, source, coin, before), 10, lambda: _payload(what, source, coin, before))
    return get_templates().TemplateResponse(request, "audit.html", {"title": "Every decision", "data": data, "outcomes": OUTCOMES})


@router.get("/audit/{decision_id}", response_class=HTMLResponse)
async def decision_page(decision_id: str, request: Request):
    if not verify_cookie(request):
        return RedirectResponse("/login", status_code=303)
    from src.ui.v2.app import get_templates
    try:
        decision = await run_in_threadpool(_decision, decision_id)
    except Exception:
        log.warning("Decision %s cannot be read", decision_id[:40], exc_info=True)
        raise HTTPException(503, "The decision journal cannot be read") from None
    if not decision:
        raise HTTPException(404, "The journal has no such decision")
    return get_templates().TemplateResponse(request, "decision.html", {"title": f"{decision['coin']} {decision['side']}", "d": decision})
