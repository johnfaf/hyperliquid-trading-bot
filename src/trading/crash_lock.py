"""When the crash buyer may use real money.

Past prices cannot show what order books cost in a crash, nor that ordering works in one.  The accounts on paper and
with test orders can, so real money waits for them.  The answer is read from their files each time it matters,
so the lock also shuts again if order books become too expensive.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from src.backtest.simulator import HOUR_MS
from src.trading.crash_buyer import crash_days, status

CRASH_DAYS = 3       # Crashes that the paper account must have bought and sold
BOOK_COST = 0.0065   # What order books may cost it on average, per side.  The tests still made money at that
GUIDE = "https://github.com/johnfaf/hyperliquid-trading-bot/blob/main/docs/crash-buyer.md#real-money"


def missing(paper: Path, test: Optional[Path] = None, alarm: Optional[Path] = None) -> List[str]:
    """What must still happen before real money may buy.  It leaves out the questions about what is not given.

    It never raises: whatever is wrong with a file must stop the buying, but not the selling.
    """
    out = []
    try:
        account = status(paper)
        days = crash_days([t for t in account["trades"] if t["closed_ms"]])
        if account["orders"] is not None:
            out.append("the file of the paper account belongs to another account")
        if days < CRASH_DAYS:
            out.append(f"the paper account has finished {days} of {CRASH_DAYS} crash days")
        if account["book_cost"] is not None and not account["book_cost"] < BOOK_COST:
            out.append(f"order books cost the paper account {account['book_cost']:.2%} per side, which must be under {BOOK_COST:.2%}")
        if account["stopped_ms"]:
            out.append("the paper account has stopped for good")
    except Exception:
        out.append("the paper account cannot be read")
    try:
        account = status(test) if test else None
        if account and not (account["orders"] and crash_days([t for t in account["trades"] if t["closed_ms"]])):
            out.append("the test orders have not bought and sold in a crash yet")
        elif account and account["waiting_ms"] and account["seen_ms"] > account["waiting_ms"] + HOUR_MS:
            out.append("a test order has been waiting for an answer for more than an hour")
    except Exception:
        out.append("the account with test orders cannot be read")
    if alarm and not alarm.exists():
        out.append("the email alarm is not set up")
    return out
