"""The crash buyers that report here: the one inside this bot, and those in containers of their own."""
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sqlite3

import config
from src.trading import crash_lock, crash_report
from src.trading.crash_buyer import crash_days, path_for
from src.ui.v2.parts import many

log = logging.getLogger(__name__)

FOLDER = Path("/crash-status")   # Where deploy/dashboard mounts what those containers write
KINDS = {"paper": ("Paper money", "Real prices, made-up money"),
         "test": ("Test orders", "Real orders with play money, on Hyperliquid's test network. Prices there are not real, so only the orders matter"),
         "real": ("Real money", "Real orders with your money")}
SHOWN_TRADES = 50


def _day(ms, shape="%Y-%m-%d %H:%M"):
    return ms and datetime.fromtimestamp(ms / 1000, timezone.utc).strftime(shape)


def _state(kind, account):
    if account["stopped_ms"]:
        return "Stopped for good", "bad"
    if not account["running"]:
        return "Not running", "bad"
    if account["late"]:
        return "Cannot sell", "bad"
    if account["open"]:
        return f"Holds {many(account['open'], 'coin')}", "good"
    if account["btc_needs"] is None:
        return "Loading prices", "neutral"
    return ("Locked", "warn") if kind == "real" and account["lock"] else ("Waits for a crash", "good")


def _view(kind, where, account):
    trades = [{**trade, "opened": _day(trade["opened_ms"]), "due": _day(trade["due_ms"]), "closed": _day(trade["closed_ms"]),
               "dollars": trade["quantity"] * trade["entry"]} for trade in account["trades"]]
    return {**account, "kind": kind, "name": KINDS[kind][0], "what": KINDS[kind][1], "where": where, "state": _state(kind, account),
            "started": _day(account["started_ms"], "%Y-%m-%d"), "seen": _day(account["seen_ms"]), "alarm_at": _day(account["alarm_ms"]),
            "trades": trades[::-1][:SHOWN_TRADES]}


def _steps(paper, test):
    """What real money waits for, as in src/trading/crash_lock.py."""
    def finished(account):
        return crash_days([t for t in account["trades"] if t["closed_ms"]]) if account else None

    done, cost, tried = finished(paper), paper and paper["book_cost"], finished(test)
    return [
        ("Paper crashes bought and sold", f"{done or 0} of {crash_lock.CRASH_DAYS}", (done or 0) >= crash_lock.CRASH_DAYS),
        ("What order books cost then", f"{cost:.2%} per side, must be under {crash_lock.BOOK_COST:.2%}" if cost is not None else "Seen at the first crash",
         cost is not None and cost < crash_lock.BOOK_COST),
        ("Test orders in a crash", "Bought and sold" if tried else "Not yet" if test else "No test orders report here", bool(tried)),
    ]


def snapshot() -> dict:
    now = datetime.now(timezone.utc)
    accounts, broken, found = [], [], {}
    sources = [("paper", "Inside this bot", lambda: crash_report.about(path_for(), int(now.timestamp() * 1000), crash_lock.missing(path_for())))
               ] if config.CRASH_BUYER_ENABLED and path_for().exists() else []
    for kind in KINDS:
        file = FOLDER / f"{kind}.json"
        if file.exists():
            sources.append((kind, "In its own container", lambda file=file: crash_report.read(file, int(now.timestamp() * 1000))))
    for kind, where, read in sources:
        try:
            account = read()
            accounts.append(_view(kind, where, account))
            found[kind] = account   # The container's own account counts for the lock, not the one inside the bot
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, json.JSONDecodeError):
            log.warning("A crash buyer cannot be read: %s, %s", kind, where, exc_info=True)
            broken.append(f"{KINDS[kind][0]}, {where[0].lower() + where[1:]}")
    trouble = [a["state"] for a in accounts if a["state"][1] == "bad"]
    return {"updated": now, "accounts": accounts, "broken": broken,
            "state": trouble[0] if trouble else accounts[0]["state"] if accounts else ("No status", "neutral"),
            "steps": _steps(found.get("paper"), found.get("test")),
            "guide": crash_lock.GUIDE.split("#")[0], "twice": sum(a["kind"] == "paper" for a in accounts) > 1}
