"""The coin dip buyer's page: its paper account, which coins are closest to a buy, and the table that it buys by."""
from collections import defaultdict
from datetime import datetime, timezone
import logging
from math import copysign
from pathlib import Path
import sqlite3

from src.signals.moments import LEAST, PLACES, Moment, cell, table
from src.trading.coin_dip_buyer import status
from src.ui.v2.dip_page import utc
from src.ui.v2.parts import many

log = logging.getLogger(__name__)

GUIDE = "https://github.com/johnfaf/hyperliquid-trading-bot/blob/main/docs/coin-dip-buyer.md"
SHOWN_TRADES, SHOWN_COINS = 50, 10
STATES = {"not running": ("Not running", "bad"), "stopped": ("Stopped for good", "bad"), "stuck": ("No prices", "bad"),
          "starting": ("Loading prices", "neutral")}
SHADES = (.001, .005, LEAST)     # A result from here on, up or down, gets the next stronger shade


def _shade(gain):
    """From -2, a loss, to 3, where it buys."""
    return max(-2, int(copysign(sum(abs(gain) >= step for step in SHADES), gain)))


def _spans(edges):
    """What to call the rows or columns between these edges: below the first, between two of them, and above the last."""
    def percent(edge):
        return f"{edge:+.3g}%".replace("-", "−") if edge else "0%"
    edges = [round(100 * edge, 1) for edge in edges]
    return [f"Below {percent(edges[0])}", *(f"{percent(low)} to {percent(high)}" for low, high in zip(edges, edges[1:])), f"Above {percent(edges[-1])}"]


def _table(coins):
    """The table of what a day brought, and which coins are at each of its moments now."""
    known, now = table(), defaultdict(list)
    for coin in coins:
        if coin["week"] is not None:
            now[cell(Moment(coin["week"], coin["distance"]))].append(coin["coin"])
    distances = _spans(known["distance"])
    return {
        "distances": distances, "from": known["from"][:4], "to": known["to"][:4], "hours": known["hours"], "coins": len(known["coins"]),
        "best_short": max(map(max, known["short"])),
        "rows": [(week, [{
            "gain": gain, "shade": _shade(gain), "coins": now[row, column],
            "where": f"{week} in a week, {distances[column]} from its average", "weeks": known["weeks"][row][column],
        } for column, gain in enumerate(known["long"][row])]) for row, week in enumerate(_spans(known["week"]))]}


def snapshot(path: Path | None) -> dict:
    now, account = datetime.now(timezone.utc), None
    try:
        account = status(path) if path and path.exists() else None
    except sqlite3.Error:
        log.warning("Coin dip buyer: the account file could not be read", exc_info=True)
    page = {"updated": now, "account": account, "guide": GUIDE, "least": LEAST, "places": PLACES, "state": ("No account", "neutral"),
            "table": _table(account["coins"] if account else ())}
    if account:
        waits = (f"Holds {many(account['open'], 'coin')}" if account["open"] else "Waits for a fall", "good")
        page["state"] = STATES.get(account["state"], waits)
        held = {trade["coin"]: trade for trade in account["trades"] if not trade["closed_ms"]}
        prices = {coin["coin"]: coin["price"] for coin in account["coins"] if coin["price"]}
        account.update(
            started=utc(account["started_ms"], "%Y-%m-%d"), seen=utc(account["seen_ms"]), decided=utc(account["decided_ms"]),
            next=utc(account["next_ms"], "%H:%M"), looked_at=sum(coin["expected"] is not None for coin in account["coins"]),
            invested=sum(trade["quantity"] * prices.get(coin, trade["entry"]) for coin, trade in held.items()))
        account["coins"] = [{**coin, "until": coin["coin"] in held and utc(held[coin["coin"]]["due_ms"], "%a %H:%M")}
                            for coin in account["coins"] if coin["expected"] is not None][:SHOWN_COINS]
        for trade in account["trades"]:
            trade.update(opened=utc(trade["opened_ms"]), closed=utc(trade["closed_ms"]), due=utc(trade["due_ms"]),
                         dollars=trade["quantity"] * trade["entry"])
        account["trades"] = account["trades"][::-1][:SHOWN_TRADES]
    return page
