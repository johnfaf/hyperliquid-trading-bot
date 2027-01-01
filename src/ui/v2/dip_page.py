"""The index dip buyer's page: its paper account, and what its rules see in the two markets."""
from datetime import datetime, timezone
import logging
from pathlib import Path
import sqlite3

from src.signals.index_dips import DIP, MONDAY, WEAK_CLOSE
from src.trading.index_dip_buyer import MAX_FEE, status
from src.ui.v2.parts import many

log = logging.getLogger(__name__)

GUIDE = "https://github.com/johnfaf/hyperliquid-trading-bot/blob/main/docs/index-dip-buyer.md"
SHOWN_TRADES = 50
STATES = {"not running": ("Not running", "bad"), "stopped": ("Stopped for good", "bad"), "stuck": ("No closing prices", "bad"),
          "starting": ("Loading prices", "neutral"), "fee": ("Fee too high to buy", "warn")}


def _utc(ms, shape="%Y-%m-%d %H:%M"):
    return ms and datetime.fromtimestamp(ms / 1000, timezone.utc).strftime(shape)


def _sees(market):
    """What each rule says about the last close, in words."""
    if market["day"] is None:
        return {}
    gap = market["slow"] and market["close"] / market["slow"] - 1
    return {
        WEAK_CLOSE: "High and low not known" if market["place"] is None else f"At {market['place']:.0%} of the day's range",
        DIP: "Not known yet" if market["rsi"] is None or gap is None
        else f"RSI {market['rsi']:.0f}, {abs(gap):.1%} {'above' if gap > 0 else 'below'} the 200-day average",
        MONDAY: f"{market['change']:+.2%} on the week's first day" if market["first"] else "Not the week's first day",
    }


def snapshot(path: Path | None) -> dict:
    now, account = datetime.now(timezone.utc), None
    try:
        account = status(path) if path and path.exists() else None
    except sqlite3.Error:
        log.warning("Index dip buyer: the account file could not be read", exc_info=True)
    page = {"updated": now, "account": account, "guide": GUIDE, "max_fee": MAX_FEE, "state": ("No account", "neutral")}
    if account:
        waits = (f"Holds {many(account['open'], 'position')}" if account["open"] else "Waits for a dip", "good")
        page["state"] = STATES.get(account["state"], waits)
        held = [trade for trade in account["trades"] if not trade["closed_ms"]]
        account.update(
            started=_utc(account["started_ms"], "%Y-%m-%d"), seen=_utc(account["seen_ms"]), next=_utc(account["next_ms"], "%a %d %b, %H:%M"),
            invested=sum(trade["quantity"] * market["price"] for trade in held for market in account["markets"] if market["market"] == trade["market"]))
        for market in account["markets"]:
            market.update(sees=_sees(market), until=[trade["until"] for trade in held if trade["market"] == market["market"]])
        for trade in account["trades"]:
            trade.update(opened=_utc(trade["opened_ms"]), closed=_utc(trade["closed_ms"]), dollars=trade["quantity"] * trade["entry"])
        account["trades"] = account["trades"][::-1][:SHOWN_TRADES]
    return page
