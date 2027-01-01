"""When to buy a dip of the S&P 500 or the Nasdaq-100: three published rules, read once a day at the US market's close.

* Weak close: the day ends in the lowest tenth of its range.  Held until the next close.
* Dip in a rise: the 2-day RSI is below 10 while the price is above its 200-day average.  Held until a close above the
  5-day average.
* Falling Monday: the first trading day of a week ends lower than the one before.  Held until the next close.

The check on past prices and the running account share this file, so that they cannot mean different things.  The
evidence is in ``docs/index-dip-buyer.md``.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from functools import lru_cache
from typing import Collection, Dict, FrozenSet, List, NamedTuple, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np

NEW_YORK = ZoneInfo("America/New_York")
WEAK_CLOSE, DIP, MONDAY = "Weak close", "Dip in a rise", "Falling Monday"
RULES = {WEAK_CLOSE: "the next close", DIP: "a close above the 5-day average", MONDAY: "the next close"}   # Until when each holds
WEAK = 0.1                # Part of the day's range, counted from its low
RSI_DAYS, RSI_BELOW = 2, 10.0
FAST_DAYS, SLOW_DAYS = 5, 200
SHARE = 1 / 3             # Of the account, for every rule that holds a market.  In all never more than the account
SMALLEST = SHARE / 4      # If less than that is left for a buy, it is not made


class Day(NamedTuple):
    """One session of the US stock market.  High and low are None where only the close is known."""
    day: date
    high: Optional[float]
    low: Optional[float]
    close: float


# ── The rules ─────────────────────────────────────────────────────

def _average(values: np.ndarray, days: int) -> np.ndarray:
    """Of the last ``days`` values; NaN before there are so many."""
    out = np.full(len(values), np.nan)
    if len(values) >= days:
        out[days - 1:] = np.lib.stride_tricks.sliding_window_view(values, days).mean(1)
    return out


def _rsi(close: np.ndarray) -> np.ndarray:
    """Wilder's relative strength index: 0 after nothing but falls, 100 after nothing but rises."""
    out, up, down = np.full(len(close), np.nan), 0.0, 0.0
    for i, change in enumerate(np.diff(close), 1):
        weight = 1 if i == 1 else 1 / RSI_DAYS
        up += (max(change, 0.0) - up) * weight
        down += (max(-change, 0.0) - down) * weight
        if up + down > 0:
            out[i] = 100 * up / (up + down)
    return out


def readings(days: Sequence[Day]) -> Dict[str, np.ndarray]:
    """What the rules look at, for every close.  NaN, or False, where it cannot be known yet."""
    high, low, close = (np.array([d[i] for d in days], dtype=float) for i in (1, 2, 3))
    with np.errstate(divide="ignore", invalid="ignore"):
        place = (close - low) / (high - low)
    weeks = [d.day.isocalendar()[:2] for d in days]
    return {
        "close": close, "place": place, "rsi": _rsi(close),
        "fast": _average(close, FAST_DAYS), "slow": _average(close, SLOW_DAYS),
        "first": np.array([False, *(a != b for a, b in zip(weeks, weeks[1:]))][:len(days)], dtype=bool),
        "change": np.r_[np.nan, close[1:] / close[:-1] - 1][:len(days)],
    }


def wanted(days: Sequence[Day]) -> Dict[str, np.ndarray]:
    """For every rule: whether it holds the market from this close to the next one."""
    r = readings(days)
    starts, ends = (r["rsi"] < RSI_BELOW) & (r["close"] > r["slow"]), r["close"] > r["fast"]
    dip, held = np.zeros(len(days), dtype=bool), False
    for i in range(len(days)):
        held = dip[i] = starts[i] or (held and not ends[i])
    return dict(zip(RULES, (r["place"] < WEAK, dip, r["first"] & (r["change"] < 0))))


def changes(held: Sequence[str], holds: Collection[str]) -> Tuple[List[str], Dict[str, str], List[str]]:
    """What happens at a close, from the rules that own a position and the rules that hold the market now.

    Returns the rules whose position is sold, those whose position another rule takes over, which saves the costs of
    selling and buying, and the rules that buy.
    """
    ended, begun = [rule for rule in held if rule not in holds], [rule for rule in holds if rule not in held]
    taken = dict(zip(ended, begun))
    return ended[len(taken):], taken, begun[len(taken):]


def share(buys: int, held: float, size: float = 1.0) -> float:
    """What part of the account each of so many buys gets, when ``held`` of it is in the market already."""
    part = min(SHARE, (1 - held) / buys) if buys else 0.0
    return part * size if part >= SMALLEST else 0.0


# ── When the US stock market is open ──────────────────────────────

class Session(NamedTuple):
    day: date
    opens: int       # Milliseconds since 1970, as the exchange counts
    closes: int


def _good_friday(year: int) -> date:
    """Two days before Easter, by the usual formula for the Gregorian calendar."""
    a, b, c = year % 19, year // 100, year % 100
    h = (19 * a + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
    k = (32 + 2 * (b % 4) + 2 * (c // 4) - h - c % 4) % 7
    month, day = divmod(h + k - 7 * ((a + 11 * h + 22 * k) // 451) + 114, 31)
    return date(year, month, day + 1) - timedelta(days=2)


@lru_cache(maxsize=None)
def _special_days(year: int) -> Tuple[FrozenSet[date], FrozenSet[date]]:
    """(Days on which the market stays closed, days on which it closes at 1 pm), by the rules of the New York Stock
    Exchange.  A day of mourning, about one in five years, is not in it: that day then counts as a quiet session."""
    def nth(month: int, weekday: int, n: int) -> date:
        first = date(year, month, 1)
        return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))

    def observed(day: date) -> date:
        return day + timedelta(days={5: -1, 6: 1}.get(day.weekday(), 0))

    new_year, independence, christmas = date(year, 1, 1), date(year, 7, 4), date(year, 12, 25)
    thanksgiving = nth(11, 3, 4)
    closed = {nth(1, 0, 3), nth(2, 0, 3), _good_friday(year), nth(6, 0, 1) - timedelta(days=7), observed(independence),
              nth(9, 0, 1), thanksgiving, observed(christmas)}
    if new_year.weekday() != 5:      # On a Saturday it is not made up for
        closed.add(observed(new_year))
    if year >= 2022:
        closed.add(observed(date(year, 6, 19)))
    early = {thanksgiving + timedelta(days=1)}
    early |= {day - timedelta(days=1) for day in (independence, christmas) if 1 <= day.weekday() <= 4}
    return frozenset(closed), frozenset(early)


def session(day: date) -> Optional[Session]:
    """When the market opens and closes on that day, or None if it does not open."""
    closed, early = _special_days(day.year)
    if day.weekday() > 4 or day in closed:
        return None
    opens, closes = (int(datetime.combine(day, at, NEW_YORK).timestamp() * 1000)
                     for at in (time(9, 30), time(13) if day in early else time(16)))
    return Session(day, opens, closes)


def sessions(since: date, until_ms: int) -> List[Session]:
    """All sessions from ``since`` on that were over by ``until_ms``, oldest first."""
    out, day = [], since
    while (found := session(day)) is None or found.closes <= until_ms:
        if found:
            out.append(found)
        day += timedelta(days=1)
    return out


def next_session(now_ms: int) -> Session:
    """The one that closes next: today's while it is not over, otherwise the one after it."""
    day = _today(now_ms)
    while (found := session(day)) is None or found.closes <= now_ms:
        day += timedelta(days=1)
    return found


def last_session(now_ms: int) -> Session:
    """The one that closed last."""
    day = _today(now_ms)
    while (found := session(day)) is None or found.closes > now_ms:
        day -= timedelta(days=1)
    return found


def _today(now_ms: int) -> date:
    return datetime.fromtimestamp(now_ms / 1000, NEW_YORK).date()
