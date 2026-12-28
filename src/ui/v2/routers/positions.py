"""Positions: the open paper trades, and with real orders also those of the exchange.

With real orders the page shows the exchange's own positions and the loss of the day, and lets a signed-in
person close a position or clear the kill switch of :class:`LiveTrader`.  Without a live trader, and in a dry
run, that part is left out.  These routes wait for the exchange, so none of them is a coroutine: each runs in
a thread of its own and holds up nobody else's page.
"""
from __future__ import annotations

from datetime import datetime, timezone
import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse

from src.core.api_manager import Priority
from src.ui.v2.auth import require_auth, verify_cookie
from src.ui.v2.cache import get_ttl, invalidate
from src.ui.v2.state import get_components
from src.ui.v2.trade_review import open_book

logger = logging.getLogger(__name__)
router = APIRouter()


def _ask(trader: Any, name: str, *arguments) -> Any:
    """What a method of the live trader returns, or None: a part that fails must not take the page down."""
    try:
        return getattr(trader, name)(*arguments)
    except Exception as exc:
        logger.warning("Real positions: %s failed: %s", name, exc)
        return None


def _exchange(trader: Any, request: Dict[str, Any]) -> Any:
    try:
        return trader.api_manager.post(request, priority=Priority.NORMAL, timeout=5)
    except Exception as exc:
        logger.warning("Real positions: the exchange did not answer %s: %s", request["type"], exc)
        return None


def _real_book(trader: Any) -> Dict[str, Any]:
    """The exchange's positions with their stops and targets.  ``None`` stands for what it did not answer."""
    held, orders = _ask(trader, "get_positions"), None
    if held:
        orders = _ask(trader, "get_open_orders")
    legs: Dict[tuple, float] = {}
    for order in orders or []:
        leg = _ask(trader, "_classify_protective_leg", order) or {}
        if leg.get("coin") and leg.get("trigger_px"):
            legs[leg["coin"].upper(), leg["leg"]] = float(leg["trigger_px"])
    mids = (_exchange(trader, {"type": "allMids"}) or {}) if held else {}
    positions = [{
        "coin": row["coin"],
        "side": row.get("side") or ("long" if float(row["size"]) > 0 else "short"),
        "size": abs(float(row["size"])),
        "entry_price": float(row.get("entry_price") or 0),
        "unrealized_pnl": float(row.get("unrealized_pnl") or 0),
        "leverage": float(row.get("leverage") or 1),
        "notional": abs(float(row["size"])) * float(row.get("entry_price") or 0),
        "sl_price": legs.get((row["coin"].upper(), "sl")),
        "tp_price": legs.get((row["coin"].upper(), "tp")),
        "mark_price": float(mids.get(row["coin"]) or 0) or None,
    } for row in held or [] if float(row.get("size") or 0)]
    return {
        "positions": positions,
        "positions_known": held is not None,
        "stops_known": not held or orders is not None,
        "totals": {"count": len(positions), "unrealized_pnl": sum(p["unrealized_pnl"] for p in positions),
                   "notional": sum(p["notional"] for p in positions)},
        "daily": {"pnl": getattr(trader, "daily_pnl", None), "realized": getattr(trader, "daily_realized_pnl", None),
                  "unrealized": getattr(trader, "daily_unrealized_pnl", None), "max_loss": getattr(trader, "max_daily_loss", None)},
        "kill_switch": _ask(trader, "get_kill_switch_state") or {"active": False, "reason": None, "status_reason": None},
    }


def _build_payload() -> Dict[str, Any]:
    bot = get_components()
    trader = bot.live_trader
    dry_run = bool(getattr(trader, "dry_run", True)) if trader else True
    return {
        "paper": open_book(),
        "live_available": trader is not None,
        "dry_run": dry_run,
        "calibration": {"live_paused": bool(bot.calibration and _ask(bot.calibration, "is_live_paused"))},
        **({"positions": [], "kill_switch": {"active": False}} if dry_run else _real_book(trader)),
    }


def _payload() -> Dict[str, Any]:
    bot = get_components()
    return get_ttl(("positions_summary", id(bot.live_trader), id(bot.calibration)), 5.0, _build_payload)


def _latest_trades(trader: Any) -> Optional[List[Dict[str, Any]]]:
    """The 25 latest trades of the real account, newest first.  None if the exchange does not answer."""
    if not getattr(trader, "public_address", None):
        return []
    fills = _exchange(trader, {"type": "userFills", "user": trader.public_address})
    if not isinstance(fills, list):
        return None
    return [{
        "at": datetime.fromtimestamp(fill["time"] / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "coin": fill["coin"],
        "order": "Buy" if fill["side"] == "B" else "Sell",
        "opened": str(fill.get("dir", "")).startswith("Open"),
        "value": float(fill["sz"]) * float(fill["px"]),
        "price": float(fill["px"]),
        "fee": float(fill.get("fee") or 0),
        "result": float(fill.get("closedPnl") or 0),
    } for fill in sorted(fills, key=lambda fill: fill["time"], reverse=True)[:25]]


@router.get("/api/positions", response_class=JSONResponse)
def positions_data(request: Request):
    if require_auth(request) is not None:
        return JSONResponse({"error": "auth_required"}, status_code=401)
    return JSONResponse(_payload())


@router.get("/positions", response_class=HTMLResponse)
def positions_page(request: Request, fragment: str = ""):
    from src.ui.v2.app import get_templates
    redirect = require_auth(request)
    if redirect is not None:
        return redirect
    if fragment == "trades":
        trader = get_components().live_trader
        trades = get_ttl(("real_trades", id(trader)), 5.0, lambda: _latest_trades(trader))
        return get_templates().TemplateResponse(request, "partials/real_trades.html", {"trades": trades})
    page = "partials/positions_summary.html" if fragment == "summary" else "positions.html"
    return get_templates().TemplateResponse(request, page, {"title": "Positions", "data": _payload()})


def _refused(status: int, error: str, message: str) -> JSONResponse:
    return JSONResponse({"error": error, "message": message}, status_code=status)


def _by_hand(request: Request, reason: str):
    """The live trader and the reason, or the answer that says why nothing is done."""
    if not verify_cookie(request):
        return None, "", _refused(401, "auth_required", "Sign in again.")
    if len(reason.strip()) < 4:
        return None, "", _refused(400, "audit_reason_required", "Say in a few words why.")
    trader = get_components().live_trader
    if trader is None:
        return None, "", _refused(503, "live_trader_unavailable", "The bot trades no real money.")
    return trader, reason.strip(), None


@router.post("/api/operator/clear_kill_switch")
def clear_kill_switch(request: Request, audit_reason: str = Form("")):
    """Let the bot trade again after its kill switch has stopped it.  The reason goes into the bot's log."""
    trader, reason, refused = _by_hand(request, audit_reason)
    if refused:
        return refused
    try:
        result = trader.operator_clear_kill_switch(reason=reason, operator="dashboard")
    except Exception as exc:
        logger.error("The kill switch could not be cleared: %s", exc, exc_info=True)
        return _refused(500, "clear_failed", str(exc))
    invalidate("positions_summary")
    return JSONResponse({"ok": True, "result": result})


@router.post("/api/operator/close_position")
def close_live_position(request: Request, coin: str = Form(...), audit_reason: str = Form("")):
    """Close one real position by hand: for a stop that is stuck, or in an emergency."""
    coin = coin.strip().upper()
    if not coin:
        return _refused(400, "coin_required", "No coin was named.")
    trader, reason, refused = _by_hand(request, audit_reason)
    if refused:
        return refused
    try:
        # An order that is still waiting could open the position again.
        waiting = trader.cancel_entry_orders_detailed(coin=coin)
        if not waiting.get("success"):
            return _refused(409, "entry_cancel_unconfirmed", "Its waiting orders could not be cancelled, so it was not closed. Try again.")
        result = trader.close_position(coin)
        held = trader.get_positions(force_fresh=True)
    except Exception as exc:
        logger.error("Closing %s by hand failed: %s", coin, exc, exc_info=True)
        return _refused(500, "close_failed", str(exc))
    closed = isinstance(held, list) and not any(str(row.get("coin", "")).upper() == coin for row in held)
    logger.warning("Closed by hand on the dashboard: %s, reason: %s, gone: %s, answer: %s", coin, reason, closed, result)
    from src.ui.v2.events import publish_event
    publish_event("operator", action="close_position", coin=coin, reason=reason, result=result)
    invalidate("positions_summary")
    invalidate("real_trades")
    answer = {"ok": closed, "coin": coin, "result": result, "pre_cancel": waiting, "flat_verified": closed}
    if not closed:
        answer["message"] = "The exchange does not show it as closed yet. Look at the list again before you repeat this."
    return JSONResponse(answer, status_code=200 if closed else 409)
