"""Fixed lower-turnover historical comparisons. No account or order interfaces."""
from collections import Counter
from datetime import UTC, datetime
from math import floor, fsum, log
from statistics import correlation, covariance, mean, stdev, variance
from typing import NamedTuple

from src.backtest.entry_validation import SETTLEMENT
from src.backtest.momentum_short_costs import DAY, FEE_BPS, MINUTE, SLIPPAGE_BPS
from src.backtest.pressure_shadow import CAPITAL, account, utc

STEP = 5 * MINUTE
HALF_SPREAD = {"BTC": .50, "ETH": .05}
PRECISION = {"BTC": 100000, "ETH": 1000}
STOCK_BPS = {"base": 2., "stress": 6.}
RULES = ("stock_gap", "momentum", "pair", "volatility")


class Candle(NamedTuple):
    open: float
    high: float
    low: float
    close: float


class Session(NamedTuple):
    day: str
    start: int
    end: int


class Position(NamedTuple):
    decision: int
    entry: int
    exit: int
    weights: dict[str, float]
    features: dict


def gap(previous, current, prices):
    """Long the largest eligible gap after a partial opening recovery. No same-bar fill."""
    choices = []
    for symbol, tape in prices.items():
        prior = tape[previous.end - STEP].close
        opened = tape[current.start].open
        confirmed = tape[current.start + 5 * STEP].close
        change = opened / prior - 1
        if -.25 <= change <= -.02 and opened < confirmed < prior:
            choices.append((change, symbol, confirmed / opened - 1))
    if not choices:
        return None
    change, symbol, recovery = min(choices)
    return Position(current.start + 6 * STEP, current.start + 7 * STEP, current.end - 3 * STEP,
                    {symbol: 1.}, {"gap": change, "recovery": recovery})


def daily(tape, t):
    return [log(tape[t - d * DAY - STEP].close) for d in range(30, -1, -1)]


def returns(levels):
    return [b - a for a, b in zip(levels, levels[1:])]


def trend(t, btc):
    change = btc[-1] - btc[0]
    side = 1 if change >= log(1.05) else -1 if change <= log(.95) else 0
    if not side or side * (btc[-1] - btc[-8]) <= 0:
        return None
    moves = returns(btc)
    fast, slow = stdev(moves[-7:]), stdev(moves)
    return Position(t, t + STEP, t + 7 * DAY - STEP, {"BTC": float(side)},
                    {"log_30d": change, "vol_7d": fast, "vol_30d": slow, "quiet": 0 < fast <= slow})


def relative_value(t, btc, eth):
    """Estimate an entry hedge from 30 completed daily returns, not the holding interval."""
    x, y = returns(btc), returns(eth)
    if not variance(x) or not variance(y):
        return None
    beta = covariance(x, y) / variance(x)
    rho = correlation(x, y)
    if not .25 <= beta <= 3 or rho < .5:
        return None
    spread = [e - beta * b for b, e in zip(btc, eth, strict=True)]
    sigma = stdev(spread[:-1])
    if sigma < 1e-8:
        return None
    z = (spread[-1] - mean(spread[:-1])) / sigma
    if abs(z) < 2:
        return None
    leg = (-1 if z > 0 else 1) / (1 + beta)
    return Position(t, t + STEP, t + 3 * DAY - STEP, {"ETH": leg, "BTC": -leg * beta},
                    {"z": z, "beta": beta, "correlation": rho})


def schedule(sessions, prices, start, stop):
    trades = {rule: [] for rule in RULES}
    coverage = Counter()
    for prev, session in zip(sessions, sessions[1:]):
        if start <= session.start < stop:
            coverage["stock_sessions"] += 1
            signal = gap(prev, session, {s: tape for s, tape in prices.items() if s not in HALF_SPREAD})
            if signal:
                trades["stock_gap"].append(signal)
    for t in range(start, stop, DAY):
        btc = daily(prices["BTC"], t)
        if datetime.fromtimestamp(t / 1000, UTC).weekday() == 0:
            coverage["mondays"] += 1
            signal = trend(t, btc)
            if signal and signal.exit < stop:
                trades["momentum"].append(signal)
                if signal.features["quiet"]:
                    trades["volatility"].append(signal)
            elif signal:
                coverage["trend_censored"] += 1
        if trades["pair"] and t < trades["pair"][-1].exit:
            coverage["pair_occupied_days"] += 1
            continue
        coverage["pair_screened_days"] += 1
        pair = relative_value(t, btc, daily(prices["ETH"], t))
        if pair and pair.exit < stop:
            trades["pair"].append(pair)
        elif pair:
            coverage["pair_censored"] += 1
    return trades, dict(coverage)


def price_leg(tape, rates, position, ticker, weight, equity, mode):
    crypto = ticker in HALF_SPREAD
    sign = 1 if weight > 0 else -1
    if not crypto and sign != 1:
        raise ValueError("stock study is long only")
    fee = FEE_BPS / 1e4 if crypto else 0.
    impact = (SLIPPAGE_BPS if crypto else STOCK_BPS)[mode] / 1e4
    half = HALF_SPREAD.get(ticker, 0.)
    start, stop = position.entry, position.exit
    a, b = tape[start].open, tape[stop].open
    entry, exit_ = (a + sign * half) * (1 + sign * impact), (b - sign * half) * (1 - sign * impact)
    scale = PRECISION.get(ticker, 1)
    quantity = floor(equity * abs(weight) / (entry * (1 + fee)) * scale) / scale
    if not quantity:
        raise ValueError("not enough equity to open every leg")
    charges = {}
    if crypto:
        for u in range((start // SETTLEMENT + 1) * SETTLEMENT, stop + 1, SETTLEMENT):
            charges[u] = sign * quantity * tape[u].open * rates[u]
    gross = sign * quantity * (b - a)
    fees = quantity * fee * (entry + exit_)
    carry = fsum(charges.values())
    net = sign * quantity * (exit_ - entry) - fees - carry
    leg = {"symbol": ticker, "side": sign, "quantity": quantity, "entry": entry, "exit": exit_,
           "gross": gross, "fees": fees, "slippage": quantity * (a + b) * impact,
           "spread": 2 * half * quantity, "funding": carry, "net": net}
    # P&L at a hypothetical market exit is affine in the current bar price.
    slope = quantity * (sign - fee) * (1 - sign * impact)
    constant = -quantity * entry * (sign + fee) - slope * sign * half
    return leg, (tape, slope, constant, charges)


def simulate(positions, prices, funding, mode, *, mark=True):
    ledger = []
    equity = peak = CAPITAL
    drawdown, last = 0., -1
    for p in positions:
        if not (last < p.decision < p.entry < p.exit and equity > 0
                and all(p.weights.values()) and abs(fsum(map(abs, p.weights.values())) - 1) < 1e-10):
            raise ValueError("overlap, invalid time, exposure or balance")
        last = p.exit
        legs, marks = zip(*(price_leg(prices[s], funding.get(s, {}), p, s, w, equity, mode)
                            for s, w in p.weights.items()), strict=True)
        totals = {k: fsum(leg[k] for leg in legs) for k in ("net", "fees", "slippage", "spread", "funding", "gross")}
        if mark:
            # Conservative intrabar bound: simultaneous best then worst on both legs.
            cash = equity + fsum(item[2] for item in marks)
            for u in range(p.entry, p.exit, STEP):
                best = worst = 0.
                for tape, slope, _, charges in marks:
                    q = tape[u]
                    cash -= charges.get(u, 0.)
                    best += slope * (q.high if slope > 0 else q.low)
                    worst += slope * (q.low if slope > 0 else q.high)
                peak = max(peak, cash + best)
                drawdown = max(drawdown, 100 * (1 - (cash + worst) / peak))
        ledger.append((p.decision, {"state": "priced", "entry": utc(p.entry), "exit": utc(p.exit),
                                    "features": p.features, "legs": legs, **totals}))
        equity += totals["net"]
        peak = max(peak, equity)
        drawdown = max(drawdown, 100 * (1 - equity / peak))
    stats = account(ledger)
    stats.update(drawdown_bound_pct=drawdown if mark else None,
                 gross=fsum(x["gross"] for _, x in ledger),
                 spread=fsum(x["spread"] for _, x in ledger),
                 funding=fsum(x["funding"] for _, x in ledger))
    return stats


def compare(positions, prices, funding, overhead):
    results = {m: simulate(positions, prices, funding, m) for m in SLIPPAGE_BPS}
    stress = results["stress"]
    ranked = sorted(zip(positions, stress["fills"], strict=True), key=lambda pair: pair[1]["net"], reverse=True)
    top = {p.decision for p, f in ranked[:5] if f["net"] > 0}
    remaining = [p for p in positions if p.decision not in top]
    stress["net_without_best_five"] = simulate(remaining, prices, funding, "stress", mark=False)["net"]
    for stats in results.values():
        stats["after_overhead"] = stats["measured_balance"] - overhead
    return results


def regime_effect(momentum, filtered):
    kept = {f["signal"] for f in filtered["fills"]}
    dropped = [f["net"] for f in momentum["fills"] if f["signal"] not in kept]
    if len(momentum["fills"]) != len(dropped) + len(kept):
        raise ValueError("filter cannot introduce entries")
    selection = -fsum(dropped)
    lift = filtered["net"] - momentum["net"]
    return {"skipped": len(dropped), "avoided_losses": -fsum(n for n in dropped if n < 0),
            "foregone_wins": fsum(n for n in dropped if n > 0), "selection": selection,
            "resizing": lift - selection, "lift": lift}
