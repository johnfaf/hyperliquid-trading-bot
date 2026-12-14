"""Fixed BTC entry hypotheses and research-only trading-cost tests. No broker dependencies."""
from collections import Counter
from dataclasses import dataclass
from math import floor, fsum
from statistics import median

from src.backtest.candle_entry_replay import block_intervals
from src.backtest.momentum_short_costs import DAY, DROP_BPS, FEE_BPS, HORIZON, HOUR, MINUTE, SLIPPAGE_BPS
from src.backtest.pressure_shadow import CAPITAL, account, utc

SHORT = ("pressure_short", "pressure_long", "exhaustion", "sweep", "compression")
LONG = ("relative_strength", "funding_fade", "slow_momentum")
RULES = SHORT + LONG
SETTLEMENT = 8 * HOUR
MIN_TRADES = 100
MIN_DAYS = 30
MIN_FACTOR = 1.25
MAX_DRAWDOWN = 10.


@dataclass(frozen=True)
class Trade:
    t: int
    entry: int
    exit: int
    side: int


def direction(value, threshold):
    return 1 if value >= threshold else -1 if value <= -threshold else 0


def signals(series, t, pressure):
    """Prices use bar open timestamps. The last confirmation minute is [t, t + 1m)."""
    btc, eth = series["btc"], series["eth"]
    before, final = btc[t - MINUTE].close, btc[t]
    move = (before / btc[t - HORIZON - MINUTE].close - 1) * 1e4
    change = (final.close / before - 1) * 1e4
    buy = final.taker_buy_usd / final.volume_usd if final.volume_usd else .5
    shock = direction(move, DROP_BPS)
    flow = int(buy >= .60) - int(buy <= .40)
    absorbed = shock and flow == shock and direction(change, 2) == -shock

    # Five disjoint 15-minute ranges, excluding the confirmation candle.
    ranges = []
    for i in range(5):
        end = t - i * HORIZON
        bars = [btc[u] for u in range(end - HORIZON, end, MINUTE)]
        ranges.append((min(b.low for b in bars), max(b.high for b in bars)))
    low, high = min(a for a, _ in ranges[:4]), max(b for _, b in ranges[:4])
    caught_low = final.low < low * .9998 and final.close > low * 1.0002
    caught_high = final.high > high * 1.0002 and final.close < high * .9998
    lo, hi = ranges[0]
    tight = hi - lo < .5 * median(b - a for a, b in ranges[1:])
    breakout = int(final.close > hi and buy >= .60) - int(final.close < lo and buy <= .40)

    # Both instruments are aligned at t. Only a previously settled funding rate is admissible.
    btc4 = before / btc[t - 4 * HOUR - MINUTE].close - 1
    eth4 = eth[t - 5 * MINUTE] / eth[t - 4 * HOUR - 5 * MINUTE] - 1
    spread = direction(btc4 - eth4, .01)
    trend = direction(before / btc[t - DAY - MINUTE].close - 1, .02)
    rate = series["funding"][(t - 10 * MINUTE) // SETTLEMENT * SETTLEMENT]
    return {"pressure_short": -int(pressure), "pressure_long": int(pressure),
            "exhaustion": -shock if absorbed else 0, "sweep": int(caught_low) - int(caught_high),
            "compression": breakout if tight else 0, "relative_strength": spread if spread * btc4 > 0 else 0,
            "funding_fade": -direction(rate, .0002), "slow_momentum": trend if trend * btc4 > 0 else 0}


def reserve(candidates, stop):
    """Each rule has its own one-position account. Reserve before accessing any returns."""
    trades = {k: [] for k in RULES}
    counts = {k: Counter() for k in RULES}
    last = -1
    for t, sides in candidates:
        if t <= last:
            raise ValueError("unordered decisions")
        last = t
        for rule in RULES:
            side = sides[rule]
            if not side:
                continue
            entry = t + MINUTE
            exit_at = t + HORIZON if rule in SHORT else entry + 4 * HOUR
            if exit_at >= stop:
                counts[rule]["boundary"] += 1
            elif trades[rule] and trades[rule][-1].exit > t:
                counts[rule]["occupied"] += 1
            else:
                counts[rule]["reserved"] += 1
                trades[rule].append(Trade(t, entry, exit_at, side))
    return trades, counts


def market(series, trade, equity, mode, half_spread, *, peak=None):
    """Full-size taker model. Prices crossing settlement include the recorded signed funding."""
    btc = series["btc"]
    side, entry, exit_at = trade.side, trade.entry, trade.exit
    if equity <= 0 or side not in (-1, 1) or entry >= exit_at:
        raise ValueError("invalid or insolvent shadow position")
    fee, impact = FEE_BPS / 1e4, SLIPPAGE_BPS[mode] / 1e4
    a = btc[entry].open + side * half_spread
    b = btc[exit_at].open - side * half_spread
    opening, closing = a * (1 + side * impact), b * (1 - side * impact)
    qty = floor(equity / (opening * (1 + fee)) * 1e5) / 1e5
    if qty <= 0:
        raise ValueError("below BTC quantity precision")
    charges = {h: side * qty * btc[h].open * series["funding"][h]
               for h in range((entry // SETTLEMENT + 1) * SETTLEMENT, exit_at + 1, SETTLEMENT)}
    funding = fsum(charges.values())
    fees = qty * fee * (opening + closing)
    gross = side * qty * (btc[exit_at].open - btc[entry].open)
    slippage = qty * (a + b) * impact
    net = side * qty * (closing - opening) - fees - funding

    # Mark a hypothetical taker exit every minute. Assume the favorable extreme comes
    # first within a bar, an upper bound on drawdown, not an intrabar trading rule.
    adverse_pct = 0.
    if peak is not None:
        slope = qty * (side - fee) * (1 - side * impact)
        cash = equity - qty * opening * (side + fee) - slope * side * half_spread
        for u in range(entry, exit_at, MINUTE):
            cash -= charges.get(u, 0.)
            bar = btc[u]
            high, low = (bar.high, bar.low) if side > 0 else (bar.low, bar.high)
            peak = max(peak, cash + slope * high)
            adverse_pct = max(adverse_pct, 100 * (1 - (cash + slope * low) / peak))
        peak = max(peak, equity + net)
        adverse_pct = max(adverse_pct, 100 * (1 - (equity + net) / peak))
    return {"state": "priced", "entry": utc(entry), "exit": utc(exit_at), "side": side,
            "quantity": qty, "open": opening, "close": closing, "gross": gross, "fees": fees,
            "spread": 2 * qty * half_spread, "slippage": slippage, "funding": funding, "net": net,
            "net_bps": net / equity * 1e4, "peak": peak, "adverse_pct": adverse_pct}


def evaluate(series, trades, mode, half_spread, *, mark=True):
    equity = peak = CAPITAL
    adverse_pct = 0.
    ledger = []
    for trade in trades:
        item = market(series, trade, equity, mode, half_spread, peak=peak if mark else None)
        if mark:
            adverse_pct = max(adverse_pct, item["adverse_pct"])
            peak = item["peak"]
        equity += item["net"]
        ledger.append((trade.t, item))
    stats = account(ledger)
    stats.update(adverse_pct=adverse_pct if mark else None, days=len({v.t // DAY for v in trades}),
                 funding=fsum(x["funding"] for _, x in ledger), gross=fsum(x["gross"] for _, x in ledger))
    return stats


def reasons(stats, overhead, benchmark):
    """Necessary retrospective conditions only; no combination authorizes an order."""
    band = stats["paired_bands_bps"]
    factor = stats["profit_factor"]
    checks = {
        "sample": stats["trades"] >= MIN_TRADES and stats["days"] >= MIN_DAYS,
        "costs": stats["net"] > overhead,
        "factor": factor > MIN_FACTOR if factor is not None else stats["wins"] > 0 and stats["worst"] >= 0,
        "drawdown": stats["adverse_pct"] < MAX_DRAWDOWN,
        "top_five": stats["without_five"] > overhead,
        "uncertainty": band is not None and min(band["signal"][0], band["lift"][0]) > 0,
        "benchmark": stats["return_pct"] / max(stats["adverse_pct"], .01) > max(0., benchmark),
    }
    return [label for label, passed in checks.items() if not passed]


def score(series, trades, half_spread, overhead, benchmark):
    base = evaluate(series, trades, "base", half_spread)
    stress = evaluate(series, trades, "stress", half_spread)
    opposite = [Trade(x.t, x.entry, x.exit, -x.side) for x in trades]
    reverse = evaluate(series, opposite, "stress", half_spread, mark=False)
    pairs = [{"t": t.t, "adverse": a["net_bps"], "control_adverse": b["net_bps"]}
             for t, a, b in zip(trades, stress["fills"], reverse["fills"], strict=True)]
    stress["paired_bands_bps"] = block_intervals(pairs, draws=1000)
    ranked = sorted(zip(trades, stress["fills"], strict=True), key=lambda p: p[1]["net"], reverse=True)
    excluded = {t.t for t, item in ranked[:5] if item["net"] > 0}
    retained = [t for t in trades if t.t not in excluded]
    stress["without_five"] = evaluate(series, retained, "stress", half_spread, mark=False)["net"]
    return {"base": base, "stress": stress, "opposite_stress_net": reverse["net"],
            "failed": reasons(stress, overhead, benchmark)}


def nominate(results):
    eligible = [key for key in RULES if not results[key]["failed"]]
    return max(eligible, key=lambda k: results[k]["stress"]["net"], default="cash")
