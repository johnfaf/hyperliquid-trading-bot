"""Weekly signals, optional account sizing, and delayed intraday portfolio exits."""
from math import fsum
from typing import NamedTuple

from src.backtest.exit_protection import DAY, STEP, WEEK, settlements
from src.backtest.lower_turnover import utc
from src.backtest.portfolio_breadth import BASKET, throttle
from src.backtest.portfolio_paths import annual
from src.backtest.shared_portfolio import (
    CAPITAL, SYMBOLS, begin, charge, history, new_book, opportunities, step, summarize,
)

DAILY_BUDGET = .015
LOSS_LIMIT = .025
TRAIL_LIMIT = .035


class Policy(NamedTuple):
    breadth: str = "original"
    weekly: bool = False
    intraday: bool = False
    scaled: bool = False
    exits: bool = True


POLICIES = {
    "selected": Policy("none"),
    "brake": Policy("none", weekly=True),
    "breadth": Policy(),
    "weekly": Policy(weekly=True),
    "time_only": Policy(exits=False),
    "strong": Policy("strong"),
    "persistent": Policy("persistent"),
    "fast": Policy(intraday=True),
    "persistent_fast": Policy("persistent", intraday=True),
    "scaled": Policy("persistent", scaled=True),
    "buffered": Policy("persistent", scaled=True, intraday=True),
}
PRIMARY = "buffered"


def votes(spot, w):
    result = []
    for s in BASKET:
        a, b, c = (spot[s][w - i * DAY].close for i in (31, 8, 1))
        result.append(int(c > max(a, b)) - int(c < min(a, b)))
    return result


def breadth_state(spot, w):
    counts = [votes(spot, w - i * DAY) for i in range(3)]

    def winner(row, minimum):
        return int(row.count(1) >= minimum) - int(row.count(-1) >= minimum)

    daily = [winner(row, 4) for row in counts]
    return {"original": daily[0], "strong": winner(counts[0], 5), "daily": daily,
            "persistent": daily[0] if daily[0] in daily[1:] else 0}


def prepare(prices, spot, start, end):
    result = []
    for w in range(start + (4 * DAY - start) % WEEK, end - WEEK + 1, WEEK):
        signals, _ = opportunities(w, history(prices, w))
        result.append((w, signals, breadth_state(spot, w)))
    return result


def check_exit(book, bars, t, opening, high_close):
    """No same-close fill. Earlier or simultaneous scheduled exits have priority."""
    current = book["cash"] + fsum(
        p["constant"] + p["slope"] * bars[s].close - p["carry"]
        for s, p in book["positions"].items())
    high_close = max(high_close, current)
    floor = max(opening * (1 - LOSS_LIMIT), high_close * (1 - TRAIL_LIMIT))
    if current > floor:
        return high_close, None
    due = t + 2 * STEP
    changed = []
    for s, pos in book["positions"].items():
        if pos["out"] > due:
            pos.update(out=due, reason="intraday")
            changed.append(s)
    event = {"observed": utc(t + STEP), "due": utc(due), "equity": current,
             "threshold": floor, "symbols": changed}
    return high_close, event if changed else None


def play(cohort, prices, rates, dates, end, months, policy, mode, *, hourly=False):
    book = new_book("selected" if policy.exits else "weekly", mode, dates)
    fills, weeks, events = [], [], []
    tier = 0
    for w, signals, state in cohort:
        aligned = {s: p for s, p in signals.items()
                   if policy.breadth == "none" or state[policy.breadth] == p["side"]}
        weights = begin(book, w, aligned, {})
        opening = high_close = book["cash"]
        factor = 1.
        if policy.weekly:
            tier, factor = throttle(tier, 1 - opening / book["peak"])
        if policy.scaled:
            # No diversification credit between the three contracts.
            risk = fsum(weight * aligned[s]["sigma"] for s, weight in weights.items())
            if risk:
                factor *= min(1., DAILY_BUDGET / risk)
        for p in book["positions"].values():
            p["budget"] *= factor
            p["weight"] *= factor
        if weights:
            times = {s: (set(range(w + DAY // 24, w + WEEK, DAY // 24)) if hourly
                         else set(settlements(s, w + STEP, w + WEEK - STEP))) for s in weights}
            for t in range(w + STEP, w + WEEK, STEP):
                active = book["positions"].keys()
                bars = {s: prices[s][t] for s in active}
                funding = {s: rates[s][t] for s in active if t in times[s]}
                fills.extend(step(book, t, bars, funding))
                if not book["positions"]:
                    break
                if policy.intraday:
                    high_close, event = check_exit(book, bars, t, opening, high_close)
                    if event:
                        events.append(event)
        if book["positions"]:
            raise ValueError("unsettled portfolio")
        charge(book, w + WEEK - 1)
        weeks.append({"week": utc(w), "balance": book["cash"], "dd_pct": book["dd"] * 100,
                      "factor": factor, "gross_weight": fsum(weights.values()) * factor})
    charge(book, end - 1)
    path = summarize(book, fills, weeks)
    path.update(dd_pct=path.pop("drawdown_pct"), events=events,
                cagr=annual(book["cash"], months) if months else None,
                return_pct=100 * (book["cash"] / CAPITAL - 1))
    if any(f["symbol"] not in SYMBOLS for f in fills):
        raise ValueError("unexpected instrument")
    return path
