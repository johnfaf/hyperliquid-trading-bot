"""Only public Hyperliquid mainnet candles, mark proxies and hourly funding."""
from math import isfinite

from scripts.fetch_hyperliquid_replay_market import fetch_funding, post
from scripts.portfolio_mainnet import BLOCK, bars, snapshot
from src.backtest.portfolio_breadth import BASKET
from src.backtest.portfolio_recovery import DAY, HOUR, STEP, SYMBOLS, WEEK, RecoveryWeek, inputs

PAIRS = {"BTC": "@142", "ETH": "@151", "SOL": "@156"}


def check_pairs(meta):
    names = {row["index"]: row["name"] for row in meta["tokens"]}
    pairs = {row["name"]: [names[i] for i in row["tokens"]] for row in meta["universe"]}
    if any(pairs.get(pair) != ["U" + s, "USDC"] for s, pair in PAIRS.items()):
        raise ValueError("spot mapping changed")


def funding(raw, start, end):
    result = {int(k): float(v) for k, v in raw.items()}
    if (sorted(result) != list(range(start, end, HOUR))
            or not all(isfinite(v) and abs(v) <= .1 for v in result.values())):
        raise ValueError("incomplete hourly funding")
    return result


def capture_warm(w):
    check_pairs(post({"type": "spotMeta"}))
    return {
        "w": w,
        "market": {s: snapshot(s, "4h", w - 31 * DAY, w) for s in SYMBOLS},
        "basket": {s: snapshot(s, "1d", w - 33 * DAY, w) for s in BASKET},
        "spot": {s: snapshot(pair, "5m", w - STEP, w) for s, pair in PAIRS.items()},
        "rates": {s: {str(t): v for t, (_, v) in fetch_funding(s, w - WEEK, w).items()} for s in SYMBOLS},
    }


def capture_week(w):
    check_pairs(post({"type": "spotMeta"}))
    return {
        "w": w,
        "market": {s: snapshot(s, "5m", w, w + WEEK) for s in SYMBOLS},
        "spot": {s: snapshot(pair, "5m", w, w + WEEK) for s, pair in PAIRS.items()},
        "rates": {s: {str(t): v for t, (_, v) in fetch_funding(s, w, w + WEEK).items()} for s in SYMBOLS},
    }


def warm(data):
    w = data["w"]
    prices, rates = {}, {}
    spot = {s: bars(data["basket"][s], s, "1d", w - 33 * DAY, w) for s in BASKET}
    for s in SYMBOLS:
        history = bars(data["market"][s], s, "4h", w - 31 * DAY, w)
        prices[s] = {t + BLOCK - STEP: bar for t, bar in history.items()}
        spot[s] = bars(data["spot"][s], PAIRS[s], "5m", w - STEP, w)
        rates[s] = funding(data["rates"][s], w - WEEK, w)
    return prices, rates, spot


def decision(data):
    return inputs(data["w"], *warm(data), hourly=True)


def complete(data, elapsed, fee):
    w = data["w"]
    if elapsed["w"] != w:
        raise ValueError("wrong execution week")
    prices, rates, spot = warm(data)
    for s in SYMBOLS:
        prices[s].update(bars(elapsed["market"][s], s, "5m", w, w + WEEK))
        spot[s].update(bars(elapsed["spot"][s], PAIRS[s], "5m", w, w + WEEK))
        rates[s].update(funding(elapsed["rates"][s], w, w + WEEK))
    return RecoveryWeek(w, prices, rates, spot, hourly=True, fee=fee)
