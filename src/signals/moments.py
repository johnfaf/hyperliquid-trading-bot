"""What a trade opened at a moment like this one brought on average a day later.

A moment is where the price of a coin stands against two of its own earlier prices: the one a week ago, and the average
of the last 20 hours.  The table in moments.json comes from every hour since 2020 of the 50 coins that were traded most
at the time, also of those that are gone by now.  Each number is the average result of a long or a short opened then and
closed 24 hours later, after costs and funding.

Of everything the bot can see about a coin, only these two numbers told anything about the next day, and only for longs:
after a deep fall within hours, prices rather recover.  How the table was made and tested on years that it had not seen:
src/backtest/moment_study.py and docs/coin-dip-buyer.md.
"""
from __future__ import annotations

import json
import math
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

from src.core.coin_names import exchange_coin
from src.data import hourly_inputs, hyperliquid_client
from src.signals.data_readiness import complete_features

AVERAGE_HOURS = 20
WEEK_HOURS = 168
HOLD_HOURS = 24
LEAST = 0.015               # What a trade must be expected to bring.  What promised less brought too little lately
MOST_TRADED = 50            # Coins that count each day, by their median volume of the last 30 days
SHARE, PLACES = .025, 20    # Of an account per coin, and coins at once
FILE = Path(__file__).with_suffix(".json")


class Moment(NamedTuple):
    week: float         # Change of the price within a week: -0.2 is a fall of 20%
    distance: float     # From the average of the last 20 hours: -0.07 is 7% below it


@lru_cache(maxsize=1)
def table() -> Dict[str, Any]:
    return json.loads(FILE.read_text(encoding="utf-8"))


def moment(price: Any, average: Any, week_ago: Any) -> Optional[Moment]:
    """None when one of the prices is not known, as for a coin that is younger than a week."""
    try:
        found = Moment(float(price) / float(week_ago) - 1, float(price) / float(average) - 1)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return found if all(map(math.isfinite, found)) and found.week > -1 else None        # -1 is a price of zero


def cell(at: Moment) -> Tuple[int, int]:
    """Its row and column in the table."""
    return bisect_right(table()["week"], at.week), bisect_right(table()["distance"], at.distance)


def expected(at: Optional[Moment], side: str = "long") -> Optional[float]:
    """The average result after such moments, as a share of the position: 0.02 is 2%."""
    if at is None:
        return None
    week, distance = cell(at)
    return table()[side][week][distance]


def is_good(coin: str, side: str) -> bool:
    """Whether a trade in this coin now would be one that is expected to bring enough."""
    known = hourly_inputs.entry_features(coin) if side in ("long", "short") else {}
    price = (hyperliquid_client.get_all_mids() or {}).get(exchange_coin(coin)) if known else None
    gain = expected(moment(price, known.get("average_price"), known.get("week_ago_price")), side)
    return gain is not None and gain >= LEAST


def expected_for(signal: Any) -> Optional[float]:
    """The same for an idea that the bot got.  Market numbers that it came without are fetched."""
    complete_features(signal)
    features = (getattr(signal, "context", None) or {}).get("features") or {}
    side = getattr(signal.side, "value", signal.side)
    return expected(moment(signal.entry_price, features.get("average_price"), features.get("week_ago_price")), side)
