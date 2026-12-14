"""Causal overlays on the frozen weekly BTC and three-day BTC/ETH opportunities."""
from collections import Counter
from math import exp, floor, fsum, isclose
from statistics import mean

from src.backtest.entry_validation import SETTLEMENT
from src.backtest.lower_turnover import (
    CAPITAL, FEE_BPS, HALF_SPREAD, PRECISION, SLIPPAGE_BPS, STEP, compare, daily, price_leg, returns, utc,
)
from src.backtest.momentum_short_costs import MAKER_FEE
from src.backtest.pressure_shadow import account

EFFICIENCY = .25
EXTREME_Z = 2.5
THROUGH_BPS = 1.


def direction(btc, t):
    """Bull/bear requires both price alignment and directional movement, otherwise abstain."""
    levels = daily(btc, t)
    closes = list(map(exp, levels))
    fast, slow = mean(closes[-10:]), mean(closes[-30:])
    distance = fsum(abs(move) for move in returns(levels))
    efficiency = (levels[-1] - levels[0]) / distance if distance else 0.
    bullish = closes[-1] > fast > slow and efficiency >= EFFICIENCY
    bearish = closes[-1] < fast < slow and efficiency <= -EFFICIENCY
    return {"direction": int(bullish) - int(bearish), "efficiency": efficiency, "fast": fast, "slow": slow}


def select(trades, btc, arm):
    selected, skipped, info = [], {}, []
    for p in trades:
        if arm == "direction":
            values = direction(btc, p.decision)
            keep = values["direction"] == p.weights["BTC"]
        elif arm == "wider":
            values = {"z": p.features["z"]}
            keep = abs(values["z"]) >= EXTREME_Z
        else:
            raise ValueError("unknown overlay")
        at = utc(p.decision)
        info.append({"signal": at, "keep": keep, **values})
        if keep:
            selected.append(p._replace(features={**p.features, **values}))
        else:
            skipped[at] = "filter"
    return selected, skipped, info


def post_eth(tape, p):
    """Reference is known before submission. Only the following bar may establish a fill."""
    sign = 1 if p.weights["ETH"] > 0 else -1
    half = HALF_SPREAD["ETH"]
    reference = tape[p.entry - STEP].close
    limit = round(reference - sign * half, 2)
    bar = tape[p.entry]
    if sign * (bar.open + sign * half - limit) <= 0:
        return "rejected", limit
    extreme = bar.low if sign > 0 else bar.high
    through = sign * (limit - extreme - sign * half)
    if through <= limit * THROUGH_BPS / 1e4:
        return "expired", limit
    return "crossed", limit


def maker_leg(tape, rates, p, equity, mode, limit):
    sign = 1 if p.weights["ETH"] > 0 else -1
    fee, maker = FEE_BPS / 1e4, MAKER_FEE / 1e4
    impact, half = SLIPPAGE_BPS[mode] / 1e4, HALF_SPREAD["ETH"]
    qty = floor(equity * abs(p.weights["ETH"]) / (limit * (1 + maker)) * PRECISION["ETH"]) / PRECISION["ETH"]
    if not qty:
        raise ValueError("insufficient ETH size")
    reference, end = tape[p.entry - STEP].close, tape[p.exit].open
    close = (end - sign * half) * (1 - sign * impact)
    fees = qty * (limit * maker + close * fee)
    charges = {u: sign * qty * tape[u].open * rates[u]
               for u in range((p.entry // SETTLEMENT + 1) * SETTLEMENT, p.exit + 1, SETTLEMENT)}
    carry = fsum(charges.values())
    leg = {"symbol": "ETH", "side": sign, "quantity": qty, "entry": limit, "exit": close,
           "gross": qty * sign * (end - reference), "fees": fees,
           "spread": qty * (sign * (limit - reference) + half),
           "slippage": qty * impact * (end - sign * half), "funding": carry,
           "net": qty * sign * (close - limit) - fees - carry}
    slope = qty * (sign - fee) * (1 - sign * impact)
    constant = -qty * limit * (sign + maker) - slope * sign * half
    return leg, (tape, slope, constant, charges)


def passive_run(fills, prices, funding, mode, hedge_steps=1, *, mark=True):
    equity = peak = CAPITAL
    previous, bound = -1, 0.
    ledger = []
    for p, limit in fills:
        hedge = p.entry + hedge_steps * STEP
        if (not previous < p.decision < p.entry < hedge < p.exit or hedge_steps not in (1, 2)
                or p.entry // SETTLEMENT != hedge // SETTLEMENT or not equity > 0
                or p.weights["ETH"] * p.weights["BTC"] >= 0
                or not isclose(fsum(map(abs, p.weights.values())), 1., abs_tol=1e-12)):
            raise ValueError("invalid passive pair window or exposure")
        previous = p.exit
        eth, e_mark = maker_leg(prices["ETH"], funding["ETH"], p, equity, mode, limit)
        btc, b_mark = price_leg(prices["BTC"], funding["BTC"], p._replace(entry=hedge), "BTC",
                                p.weights["BTC"], equity, mode)
        legs = [eth, btc]
        totals = {k: fsum(leg[k] for leg in legs) for k in ("net", "fees", "spread", "slippage", "funding", "gross")}
        if mark:
            # ETH can fill anywhere in the first bar. Include its full adverse extreme,
            # but never give the portfolio a BTC hedge before the modeled response.
            cash = equity
            for u in range(p.entry, p.exit, STEP):
                best = worst = 0.
                for tape, slope, constant, charges in ((e_mark,) if u < hedge else (e_mark, b_mark)):
                    cash -= charges.get(u, 0.)
                    bar = tape[u]
                    best += constant + slope * (bar.high if slope > 0 else bar.low)
                    worst += constant + slope * (bar.low if slope > 0 else bar.high)
                peak = max(peak, cash + best)
                bound = max(bound, 100 * (1 - (cash + worst) / peak))
        ledger.append((p.decision, {"state": "priced", "entry_window": utc(p.entry), "hedge": utc(hedge),
                                    "exit": utc(p.exit), "features": p.features, "legs": legs, **totals}))
        equity += totals["net"]
        peak = max(peak, equity)
        bound = max(bound, 100 * (1 - equity / peak))
    stats = account(ledger)
    stats.update(drawdown_bound_pct=bound if mark else None,
                 gross=fsum(row["gross"] for _, row in ledger), funding=fsum(row["funding"] for _, row in ledger),
                 spread=fsum(row["spread"] for _, row in ledger))
    return stats


def attribute(original, variant, skipped, passive):
    """Value removed trades at baseline size, then reprice retained legs at baseline quantities."""
    prior = {x["signal"]: x for x in original["fills"]}
    kept = {x["signal"]: x for x in variant["fills"]}
    if (len(prior) != original["trades"] or len(kept) != variant["trades"]
            or kept.keys() & skipped.keys() or prior.keys() != kept.keys() | skipped.keys()):
        raise ValueError("unmatched cohort")
    impact = {k: 0. for k in ("filter", "expired", "rejected")}
    for stamp, reason in skipped.items():
        impact[reason] -= prior[stamp]["net"]
    fees = prices = 0.
    for stamp, row in kept.items():
        control = prior[stamp]
        if control["exit"] != row["exit"]:
            raise ValueError("changed exit")
        for old, new in zip(control["legs"], row["legs"], strict=True):
            if any(old[k] != new[k] for k in ("symbol", "side", "exit")):
                raise ValueError("changed leg")
            rate = MAKER_FEE if passive and old["symbol"] == "ETH" else FEE_BPS
            fees += old["quantity"] * (old["entry"] * FEE_BPS - new["entry"] * rate) / 1e4
            prices += old["quantity"] * old["side"] * (old["entry"] - new["entry"])
    lift = variant["net"] - original["net"]
    return {"skipped": dict(Counter(skipped.values())), "selection": impact, "fixed_size_fee_saving": fees,
            "fixed_size_price_effect": prices, "sizing": lift - fsum(impact.values()) - fees - prices, "lift": lift}


def overlay(trades, original, prices, funding, overhead, *, rule=None, passive=False):
    if rule:
        chosen, skipped, decisions = select(trades, prices["BTC"], rule)
    else:
        chosen, skipped, decisions = trades, {}, []
    orders = []
    if passive:
        fills = []
        for p in chosen:
            state, limit = post_eth(prices["ETH"], p)
            orders.append({"signal": utc(p.decision), "submit": utc(p.entry), "limit": limit, "state": state})
            if state == "crossed":
                fills.append((p, limit))
            else:
                skipped[utc(p.decision)] = state
        results = {m: passive_run(fills, prices, funding, m) for m in SLIPPAGE_BPS}
        ranked = sorted(zip(fills, results["stress"]["fills"], strict=True), key=lambda x: -x[1]["net"])
        excluded = {p.decision for (p, _), row in ranked[:5] if row["net"] > 0}
        reduced = [(p, limit) for p, limit in fills if p.decision not in excluded]
        results["stress"]["net_without_best_five"] = passive_run(reduced, prices, funding, "stress", mark=False)["net"]
        results["stress"]["later_hedge_net"] = passive_run(fills, prices, funding, "stress", 2, mark=False)["net"]
    else:
        results = compare(chosen, prices, funding, overhead)
    for m, stats in results.items():
        stats["after_overhead"] = stats["measured_balance"] - overhead
        stats["change"] = attribute(original[m], stats, skipped, passive)
    return {**results, "decisions": decisions, "orders": orders}
