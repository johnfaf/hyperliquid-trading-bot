"""Closed-bar inputs for the directional view of tradingview/HLTradeMap.pine."""
from math import isfinite, log

import requests

from scripts.run_portfolio_shadow import candles
from scripts.run_trailing_shadow import MONDAY
from src.backtest.exit_protection import BLOCK, DAY, STEP, WEEK, Trail, advance, scale, signal, width
from src.backtest.lower_turnover import Candle
from src.backtest.portfolio_breadth import BASKET, TILT
from src.backtest.portfolio_intraday import votes
from src.backtest.shared_portfolio import EQUAL, SYMBOLS


def monday(t):
    return t - (t - MONDAY) % WEEK


def window(t):
    # The 00:05 UTC entry bar must be confirmed. Never replay a missed entry.
    return 2 * STEP <= t - monday(t) < 2 * STEP + 120_000


def spot_days(coin, w):
    if coin not in BASKET:
        raise ValueError("unexpected breadth input")
    start = w - 31 * DAY
    params = dict(symbol=coin + "USDT", interval="1d", startTime=start, endTime=w - 1, limit=31)
    with requests.Session() as client:
        client.trust_env = False
        r = client.get("https://api.binance.com/api/v3/klines", params=params,
                       timeout=(3, 5), allow_redirects=False)
        if r.status_code != 200 or len(r.content) > 50000:
            raise ValueError("spot feed unavailable")
        rows = r.json()
    result = {}
    for t, row in zip(range(start, w, DAY), rows, strict=True):
        bar = Candle(*map(float, row[1:5]))
        if (row[0] != t or row[6] != t + DAY - 1 or not all(map(isfinite, bar))
                or not 0 < bar.low <= min(bar.open, bar.close) <= max(bar.open, bar.close) <= bar.high):
            raise ValueError("incomplete spot history")
        result[t] = bar
    return result


def levels(coin, end, step, count):
    bars = candles(coin, end, step, count)
    return {end - i * step - STEP: bar for i, bar in enumerate(reversed(bars))}


def candidates(w):
    """No carry, hedges, replay files or Telegram-supplied signals."""
    if w != monday(w):
        raise ValueError("expected Monday UTC")
    ballot = votes({s: spot_days(s, w) for s in BASKET}, w)
    breadth = int(ballot.count(1) >= 4) - int(ballot.count(-1) >= 4)
    if not breadth:
        return []
    daily = {s: levels(s, w, DAY, 31) for s in SYMBOLS}
    positions = {s: signal(tape, w, s) for s, tape in daily.items()}
    eth = int(positions["ETH"].weights["ETH"]) if positions["ETH"] else 0

    def changes(days):
        return {s: tape[w - STEP].close / tape[w - STEP - days * DAY].close
                for s, tape in daily.items()}

    week = changes(7)
    weights = TILT if eth * (week["ETH"] - (week["BTC"] + week["SOL"]) / 2) > 0 else EQUAL
    impulse = {s: log(value) for s, value in changes(3).items()}
    own = eth * impulse["ETH"]
    relative = own - eth * (impulse["BTC"] + impulse["SOL"]) / 2
    factor = 1 if min(own, relative) > 0 else .25 if max(own, relative) < 0 else .5
    proposals = []
    for coin, p in positions.items():
        if not p or p.weights[coin] != breadth:
            continue
        anchor = candles(coin, w + 2 * STEP, STEP, 1)[0].open
        multiple = None if coin == "ETH" else width(levels(coin, w, BLOCK, 7), w, breadth)
        proposals.append(dict(week=w, coin=coin, side=breadth, votes=ballot.count(breadth),
                              weight=weights[coin] * (factor if coin == "ETH" else 1),
                              anchor=anchor, unit=scale(p, anchor), multiple=multiple))
    return proposals


def follow(plan, prior, now):
    """Replay only completed 5m bars since the last durable checkpoint."""
    expiry = plan["week"] + WEEK - STEP
    if now >= expiry:
        return {"due": expiry, "reason": "weekly"}
    if "due" in prior or plan["coin"] == "ETH":
        return prior
    coin, side = plan["coin"], plan["side"]
    start = prior.get("next", plan["week"] + STEP)
    end = min(now // STEP * STEP, expiry - 2 * STEP)
    if end <= start:
        return prior
    trail = Trail(*prior.get("trail", ()))
    multiple = prior.get("multiple", plan["multiple"])
    end = min(end, start + 100 * STEP)
    for t, bar in zip(range(start, end, STEP), candles(coin, end, STEP, (end - start) // STEP), strict=True):
        if t % BLOCK == 0:
            multiple = width(levels(coin, t, BLOCK, 7), t, side)
        trail, reason = advance(trail, bar, side, plan["anchor"], plan["unit"], multiple, coin == "SOL")
        if reason:
            return {"due": t + 2 * STEP, "reason": reason}
    return {"next": end, "trail": list(trail), "multiple": multiple}
