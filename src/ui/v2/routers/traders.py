"""The wallets that the bot found: what each one earned, whether it looks like a bot, and whether it is copied.

One can be left out by hand.  The bot then neither copies it nor trades what it learned from it, until it is
followed again.
"""
from contextlib import closing
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import re
import sqlite3

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

import config
from src.data import database as db
from src.discovery.wallet_automation_evidence import MIN_OBSERVATIONS
from src.ui.v2.auth import verify_cookie
from src.ui.v2.cache import get_ttl, invalidate
from src.ui.v2.desk import read_sqlite
from src.ui.v2.parts import copied_wallets, cost_tests
from src.ui.v2.trade_review import COLUMNS, normalize

log = logging.getLogger(__name__)
router = APIRouter()
_ADDRESS = re.compile(r"0x[a-fA-F0-9]{40}")
SHOWN = 200

SIGNS = {
    "trade_frequency": "Trades more often than a person can",
    "timing_regularity": "Trades at regular intervals",
    "size_uniformity": "Always trades the same amount",
    "pnl_pattern": "Many tiny profits",
    "liquidation_rate": "Is often liquidated",
    "session_pattern": "Never sleeps",
}
STYLES = {
    "scalper": "More than 50 orders a day",
    "day_trader": "10 to 50 orders a day",
    "swing_trader": "2 to 10 orders a day",
    "position_trader": "Fewer than 2 orders a day",
}


def _dict(raw):
    try:
        found = raw if isinstance(raw, dict) else json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _number(raw):
    try:
        value = float(raw or 0)
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) else 0.0


def short(address):
    return f"{address[:8]}…{address[-6:]}"


def _bot(meta):
    """What the search saw when it looked for signs that a program trades here."""
    seen = _dict(meta.get("bot_detector"))
    score, old_score = _number(seen.get("score")), _number(meta.get("bot_score"))
    if seen.get("flagged") is True or meta.get("status") == "bot_detected":
        return "Looks like a bot", "bad"
    if score >= 0.30 or old_score >= 1:
        return "Some signs of a bot", "warn"
    if seen.get("score") is not None and _number(seen.get("observations")) >= MIN_OBSERVATIONS:
        return "No signs of a bot", "good"
    return "Not enough seen", "neutral"


def _seconds(text):
    try:
        return datetime.fromisoformat(text).timestamp()
    except (TypeError, ValueError):
        return None


def _wallet(row, copied, tested):
    meta, won = _dict(row.get("metadata")), _number(row.get("win_rate"))
    address = str(row.get("address") or "")
    test = tested.get(address.lower())
    return {
        "address": address, "short": short(address),
        "closed": int(_number(row.get("trade_count"))), "won": won / 100 if won > 1 else won,
        "profit": _number(row.get("total_pnl")),
        "per_100": 100 * _number(row.get("roi_pct")),   # stored as profit per dollar traded
        "account": _number(row.get("account_value")),
        "after_costs": test and test["penalised_pnl"],
        "copied": copied.get(address.lower()),
        "bot": _bot(meta),
    }


def _summary_payload():
    try:
        rows = [row for row in db.get_active_traders() if isinstance(row, dict)]
        left_out = db.traders_left_out()
        bots = db.get_known_bot_addresses() or ()
    except Exception as exc:
        log.warning("The wallets cannot be read: %s", exc)
        return {"available": False, "rows": [], "left_out": [], "totals": {}}
    tested = cost_tests()
    copied = copied_wallets(tested)
    good = [row for row in rows if db.trader_meets_evidence_bar(row)]
    wallets = sorted((_wallet(row, copied, tested) for row in good), key=lambda w: (-w["profit"], w["address"]))
    return {
        "available": True,
        "rows": wallets[:SHOWN],
        "left_out": [{"address": row["address"], "short": short(row["address"]), "why": row["left_out_why"],
                      "at": (row["left_out_at"] or "")[:10]} for row in left_out],
        "totals": {
            "active": len(wallets), "copied": len(copied),
            "known_bots": len(bots) - len(left_out),
            "low_evidence_hidden": len(rows) - len(good),
            "total_tracked": len(rows) + len(bots),
        },
    }


def _trader_payload(address):
    row = db.get_trader(address)
    if not row:
        return None
    tested, meta = cost_tests(), _dict(row.get("metadata"))
    copied, evidence = copied_wallets(tested), _dict(meta.get("bot_detector"))
    wallet, key = _wallet(row, copied, tested), str(row["address"]).lower()
    look, checked = copied.get(key) or {}, _seconds(row.get("last_updated"))
    held, seen, fills, copies = look.get("positions"), look.get("at") or checked, [], []
    try:
        with closing(read_sqlite(Path(config.DB_PATH))) as conn:
            if held is None:
                rows = conn.execute("""
                    SELECT coin, side, size, entry_price, leverage, timestamp FROM position_snapshots
                    WHERE lower(trader_address) = ? ORDER BY timestamp DESC, id DESC LIMIT 60
                """, (key,)).fetchall()
                # The search writes the wallet, then what it holds.  Older rows are from an earlier search.
                held = {r["coin"]: dict(r) for r in rows if (_seconds(r["timestamp"]) or 0) >= (checked or 0) - 60}
            trades = conn.execute(f"SELECT {COLUMNS} FROM paper_trades WHERE metadata LIKE ? ORDER BY id DESC LIMIT 500",
                                  (f"%{key}%",)).fetchall()
            copies = [trade for trade in map(normalize, trades) if trade["copy"] and trade["wallet"] == key]
            if key in tested:
                fills = [dict(r) for r in conn.execute("""
                    SELECT coin, side, direction, original_price AS price, size, time_ms, closed_pnl, is_liquidation
                    FROM wallet_fills WHERE lower(wallet_address) = ? ORDER BY time_ms DESC LIMIT 30
                """, (key,))]
    except sqlite3.Error:
        log.warning("Not everything about wallet %s can be read", short(key), exc_info=True)
    done = [trade["pnl"] for trade in copies if trade["status"] == "closed" and trade["pnl"] is not None]
    signs = _dict(evidence.get("signals"))
    status = str(meta.get("status") or "")
    return {
        **wallet,
        "active": bool(row.get("active")), "left_out": status == db.LEFT_OUT and {
            "why": meta.get("left_out_why"), "at": str(meta.get("left_out_at") or "")[:10]},
        "enough": db.trader_meets_evidence_bar(row),
        "first_seen": str(row.get("first_seen") or "")[:10], "checked": str(row.get("last_updated") or "")[:16].replace("T", " "),
        "orders": int(_number(meta.get("raw_fill_count"))), "capped": bool(meta.get("sample_is_capped")),
        "style": STYLES.get(meta.get("trading_frequency")), "size": _number(meta.get("avg_trade_size")) or None,
        "average_win": _number(meta.get("avg_win")) or None, "average_loss": _number(meta.get("avg_loss")) or None,
        "liquidations": meta.get("liquidations"),
        "test": tested.get(key),
        "signs": [(name, _number(signs[sign])) for sign, name in SIGNS.items() if sign in signs],
        "bot_score": _number(evidence["score"]) if evidence.get("score") is not None else None,
        "bot_limit": _number(evidence.get("threshold")) or None,
        "held": [{"coin": coin, **position} for coin, position in sorted((held or {}).items())],
        "seen": seen and datetime.fromtimestamp(seen, timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "fills": [{**fill, "at": datetime.fromtimestamp(fill["time_ms"] / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M")} for fill in fills],
        "copies": {"open": sum(trade["status"] == "open" for trade in copies), "closed": len(done),
                   "won": sum(pnl > 0 for pnl in done), "result": math.fsum(done), "latest": copies[:10]},
    }


@router.get("/api/traders", response_class=JSONResponse)
async def traders_data(request: Request):
    if not verify_cookie(request):
        return JSONResponse({"error": "auth_required"}, status_code=401)
    return JSONResponse(await run_in_threadpool(_summary_payload))


@router.get("/traders", response_class=HTMLResponse)
async def traders_page(request: Request):
    if not verify_cookie(request):
        return RedirectResponse("/login", status_code=303)
    from src.ui.v2.app import get_templates
    data = await run_in_threadpool(get_ttl, ("traders",), 15, _summary_payload)
    return get_templates().TemplateResponse(request, "traders.html", {
        "title": "Traders", "data": data, "enough": config.TRADER_MIN_CLOSED_TRADES})


@router.get("/traders/{address}", response_class=HTMLResponse)
async def trader_page(address: str, request: Request):
    if not verify_cookie(request):
        return RedirectResponse("/login", status_code=303)
    from src.ui.v2.app import get_templates
    wallet = await run_in_threadpool(_trader_payload, address) if _ADDRESS.fullmatch(address) else None
    if wallet is None:
        raise HTTPException(404, "The bot does not know this wallet")
    return get_templates().TemplateResponse(request, "trader.html", {
        "title": f"Wallet {wallet['short']}", "w": wallet})


async def _change(request, address, act):
    if not verify_cookie(request):
        return JSONResponse({"error": "auth_required"}, status_code=401)
    if not _ADDRESS.fullmatch(address) or not await run_in_threadpool(act):
        return JSONResponse({"error": "not_found", "message": "The bot does not know this wallet."}, status_code=404)
    invalidate(("traders",))
    return JSONResponse({"ok": True, "address": address})


@router.post("/api/traders/{address}/leave_out")
async def leave_out(address: str, request: Request, audit_reason: str = Form("")):
    why = " ".join(audit_reason.split())[:200]
    if verify_cookie(request) and len(why) < 4:
        return JSONResponse({"error": "reason_required", "message": "Say why, in at least four letters."}, status_code=400)
    answer = await _change(request, address, lambda: db.leave_trader_out(address, why))
    if answer.status_code == 200:
        log.warning("Wallet %s is left out by hand: %s", short(address), why)
    return answer


@router.post("/api/traders/{address}/follow")
async def follow(address: str, request: Request):
    answer = await _change(request, address, lambda: db.follow_trader_again(address))
    if answer.status_code == 200:
        log.warning("Wallet %s is followed again", short(address))
    return answer
