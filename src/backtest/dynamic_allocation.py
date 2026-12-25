"""Causal consensus sizing, range reversion and order-flow checks for paper research."""
from math import isfinite
from statistics import stdev

from src.backtest.maker_allocation import choose, train as fit_markets
from src.backtest.market_selector import DIRECTION, HOUR, observe
from src.trading.paper_watch import technicals

DAYS = (30, 60, 90, 365)
SIDE = dict(DIRECTION, range_long=1, range_short=-1)
SLEEVE = 10000 / 3


def train(records, cutoff):
    return dict(cutoff=cutoff, models={
        str(days): fit_markets([r for r in records if r["at"] >= cutoff-days*24*HOUR and r["end"] < cutoff], cutoff)
        for days in DAYS})


def pressure(buy, sell):
    if min(buy, sell) < 0 or not all(map(isfinite, (buy, sell, buy+sell))):
        raise ValueError("invalid flow")
    return dict(usd=buy+sell, imbalance=(buy-sell)/(buy+sell) if buy+sell else 0.)


def features(closed, t, flow):
    row = observe(closed, t)
    sigma = stdev(closed[-24:])
    z = (closed[-1] - row["sma24"]) / sigma if sigma else 0.
    tech = technicals(closed, t)
    quiet = abs(row["efficiency"]) < .2 and tech["hourly_sigma"] < .008
    raw = ("range_long" if z <= -1.5 else "range_short" if z >= 1.5 else None) if quiet else None
    reversal = raw if raw and flow and SIDE[raw] * flow["imbalance"] >= .10 else None
    return dict(row, z=z, flow=flow, raw=raw, reversal=reversal, vol=tech["factor"])


def decide(row, model):
    if model["cutoff"] > row["at"]:
        raise ValueError("future allocation model")
    return {d: choose(row, m) for d, m in model["models"].items()}


def allocation(row, pick, *, use_range=False):
    a, b = pick["pooled"], pick["specialist"]
    if a and b:
        if SIDE[a] != SIDE[b]:
            return None, 0., "conflict"
        return a, 1., "agreement"
    if a or b:
        return a or b, row["vol"] * 750 / SLEEVE, "defensive"
    if use_range and row["reversal"]:
        return row["reversal"], row["vol"] * 750 / SLEEVE, "range"
    return None, 0., "cash"


def liquid(flow, side, requested):
    return bool(flow and flow["usd"] >= requested * 20 and side * flow["imbalance"] >= -.2)


def level_fill(quote, side, allocation, reference):
    """Screen with opening information. Only the fill check uses subsequent events."""
    if not quote or quote["status"] != "observed":
        return None, "no_depth"
    bid, ask = quote["bid"]["limit"], quote["ask"]["limit"]
    level = quote["bid" if side > 0 else "ask"]
    limit = level["limit"]
    if not 0 < bid < ask or ask/bid-1 > .0002 or abs(limit/reference-1) > .002:
        return None, "wide_or_stale"
    if level["depth_usd"] < 3 * allocation:
        return None, "thin"
    if "crossed" in level:
        # Old frames only constrain price and simultaneous directional flow, not queue priority.
        ok = level["crossed"]
    else:
        ok = level["through_usd"] >= allocation or level["at_usd"] >= level["ahead_usd"] + allocation
    return limit, "filled" if ok else "expired"
