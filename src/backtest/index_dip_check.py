"""The rules of the index dip buyer in the strategy check, on daily prices of the funds SPY and QQQ since 2003.

Hyperliquid has had its two index markets only since October 2025 and March 2026.  The funds follow the same indices.
"""
from __future__ import annotations

import time
from datetime import date, datetime
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import requests

from src.backtest.simulator import DAY_MS, Costs, Exits, Limits, Market, Order, simulate
from src.backtest.strategy_check import check, runs_needed
from src.signals.index_dips import NEW_YORK, RULES, Day, changes, session, share, wanted

FUNDS = {"S&P 500": "SPY", "Nasdaq-100": "QQQ"}
SINCE = date(2003, 1, 1)
PUBLISHED = date(2013, 5, 13)    # The last of the three rules.  Whoever wrote them had not seen what came after
TRIED = 30                       # Ideas that were tried along with these rules, which raises the bar for each of them
COSTS = Costs(fee_bps=0.9, slippage_bps=1.0)
FUNDING = 0.055                  # A year, Hyperliquid's usual rate for index markets
LIMITS = Limits(max_positions=len(RULES) * len(FUNDS), max_exposure=1.1, max_delay_ms=DAY_MS)
URL = "https://query1.finance.yahoo.com/v8/finance/chart/"


def download() -> Dict[str, List[Day]]:
    """Daily prices of both funds from Yahoo Finance.  They leave out dividends, as Hyperliquid's markets do."""
    found = {market: _daily(fund) for market, fund in FUNDS.items()}
    both = sorted(set.intersection(*map(set, found.values())))
    return {market: [days[day] for day in both] for market, days in found.items()}


def _daily(fund: str) -> Dict[date, Day]:
    first = datetime(SINCE.year, SINCE.month, SINCE.day, tzinfo=NEW_YORK)
    answer = requests.get(URL + fund, timeout=60, headers={"User-Agent": "strategy-check/1.0"}, params={
        "interval": "1d", "period1": int(first.timestamp()), "period2": int(time.time())})
    answer.raise_for_status()
    chart = answer.json()["chart"]["result"][0]
    prices, days = chart["indicators"]["quote"][0], {}
    for at, high, low, close in zip(chart["timestamp"], prices["high"], prices["low"], prices["close"]):
        day = datetime.fromtimestamp(at, NEW_YORK).date()
        known = session(day)
        if close and not (known and known.closes > time.time() * 1000):      # Today's close comes at the close
            days[day] = Day(day, high, low, close)
    return days


def orders(markets: Mapping[str, Sequence[Day]], funding: float = FUNDING) -> Tuple[Dict[str, Market], List[Order]]:
    """The rules as orders for the simulator, which buy and sell at the closing price.

    Sessions count as days without weekends, so trades that are moved to random dates always find a price.  Every
    session has two bars, so that what is held is valued at the last close.  The simulator holds a market only once,
    so each market is in it once for every rule.  What is still held at the end is left out.
    """
    days = [d.day for d in next(iter(markets.values()))]
    if any([d.day for d in prices] != days for prices in markets.values()):
        raise ValueError("the markets need prices of the same days")
    at = np.arange(len(days)) * DAY_MS
    gaps = np.array([0, *((b - a).days for a, b in zip(days, days[1:]))])
    bars, out = {}, []
    for name, prices in markets.items():
        close = np.repeat([d.close for d in prices], 2)
        market = Market(np.ravel([at, at + DAY_MS // 2], "F"), close, close, close, close, funding=(at, funding / 365 * gaps))
        bars.update({f"{name} {n}": market for n in range(len(RULES))})
    rules = {name: wanted(prices) for name, prices in markets.items()}
    held: Dict[str, Dict[str, Tuple[str, int, float]]] = {name: {} for name in markets}     # Rule -> slot, bought, part
    for i in range(len(days)):
        buys = {}
        for name, lots in held.items():
            sold, taken, buys[name] = changes(list(lots), [rule for rule, holds in rules[name].items() if holds[i]])
            for rule in sold:
                slot, bought, part = lots.pop(rule)
                out.append(Order(slot, 1, int(at[bought]), part, tag="index_dips", exits=Exits(
                    stop_pct=0.95, max_hold_ms=int(at[i] - at[bought]), on_reverse_signal=False)))
            for old, new in taken.items():
                lots[new] = lots.pop(old)
        part = share(sum(map(len, buys.values())), sum(lot[2] for lots in held.values() for lot in lots.values()))
        for name, new in buys.items() if part else ():
            free = [slot for slot in bars if slot.startswith(name) and slot not in {lot[0] for lot in held[name].values()}]
            held[name].update({rule: (slot, i, part) for rule, slot in zip(new, free)})
    return bars, out


def judge(markets: Mapping[str, Sequence[Day]], costs: Costs = COSTS, holdout: date = PUBLISHED, runs: int = 200) -> Dict[str, Any]:
    """The verdict of the strategy check, and the result of every year."""
    days = [d.day for d in next(iter(markets.values()))]
    bars, rule = orders(markets)
    split = next(i for i, day in enumerate(days) if day >= holdout)
    report = check(bars, rule, start=0, holdout=split * DAY_MS, end=len(days) * DAY_MS, costs=costs, limits=LIMITS,
                   runs=runs_needed(TRIED, runs), checked_together=TRIED)
    whole, years = simulate(bars, rule, costs=costs, limits=LIMITS, curve_time=()), {}
    value = whole.capital
    for year in sorted({day.year for day in days}):
        gain = sum(t["net"] for t in whole.trades if days[t["exit_time"] // DAY_MS].year == year)
        years[year], value = gain / value, value + gain
    return {**report, "years": years, "from": days[0], "split": days[split], "to": days[-1]}
