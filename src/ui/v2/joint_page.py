"""The joint account's page: what each of its three parts brought, and how the pool is doing."""
from datetime import datetime, timezone
import logging
from pathlib import Path
import sqlite3

import config
from src.trading.joint_account import DRIFT, PARTS, POOL, SHARE, status
from src.ui.v2.desk import chart_lines
from src.ui.v2.dip_page import utc

log = logging.getLogger(__name__)

GUIDE = "https://github.com/johnfaf/hyperliquid-trading-bot/blob/main/docs/joint-account.md"
SHOWN_WEEKS, CHART_POINTS = 26, 400
PAGES = {"crash": "/crash-buyer", "dips": "/index-dip-buyer", "pool": f"https://app.hyperliquid.xyz/vaults/{POOL}"}
STATES = {"not running": ("Not running", "bad"), "stopped": ("Stopped for good", "bad"), "asking": ("Asks about the pool", "neutral"),
          "pool": ("The pool lost money", "warn")}


def _does(buyer):
    """What one of the two buyers does now, in words."""
    if buyer["silent"]:
        return f"No report since {utc(buyer['seen_ms'])} UTC" if buyer["seen_ms"] else "No report yet"
    share = buyer["invested"] * buyer["size"]
    return (f"Holds {share:.0%} of the account" if share else "Holds nothing") + (", at half size" if buyer["size"] < 1 else "")


def _chart(gains):
    """The gain of the account, and what it would be without the pool, from the start until now."""
    if len(gains) < 24:
        return None
    shown = [(0.0, 0.0), *gains[:-1:len(gains) // CHART_POINTS + 1], gains[-1]]
    return {**chart_lines(*zip(*shown)), "account": gains[-1][0], "without": gains[-1][1]}


def snapshot(path: Path | None) -> dict:
    now, account = datetime.now(timezone.utc), None
    try:
        account = status(path) if path and path.exists() else None
    except sqlite3.Error:
        log.warning("Joint account: the account file could not be read", exc_info=True)
    page = {"updated": now, "account": account, "guide": GUIDE, "cost": config.JOINT_ACCOUNT_SERVER_COST, "state": ("No account", "neutral"),
            "least": SHARE - DRIFT, "most": SHARE + DRIFT}
    if account:
        gain = round(account["value"] / account["start"] - 1, 3)
        page["state"] = STATES.get(account["state"]) or (
            (f"No {' and no '.join(account['silent'])}", "warn") if account["state"] == "waiting" else
            (f"{gain:+.1%} so far" if gain else "Runs", "good" if gain >= 0 else "neutral"))
        does = {buyer: "Left" if account["stopped_ms"] else _does(row) for buyer, row in account["buyers"].items()}
        does["pool"] = (f"{account['fall']:.1%} below its best value" if account["fall"] >= .0005 else "At its best value") + (
            f". The exchange shows {account['yearly']:.1%} a year for it" if account["yearly"] is not None else "")
        account.update(started=utc(account["started_ms"], "%Y-%m-%d"), seen=utc(account["seen_ms"]), weeks=account["weeks"][:SHOWN_WEEKS],
                       chart=_chart(account.pop("gains")),
                       parts=[(name[0].upper() + name[1:], PAGES[part], does.get(part, "Switched off"), account["brought"][part])
                              for part, name in PARTS.items()])
    return page
