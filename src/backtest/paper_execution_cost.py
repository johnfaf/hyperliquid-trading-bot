"""Historical paper-entry diagnostics, independent of the BTC forward study."""

from collections import Counter, defaultdict
from math import fsum, isfinite

from src.signals.flow_absorption import SLOT_MS

HOUR = 3_600_000
HORIZON = 15 * 60_000
DELAYS = {"immediate": 0, "wait_60s": 60_000}
SLIPPAGE_BPS = {"base": 1., "stress": 4.}
FEE_BPS = 4.5
BUDGET = 75.
COMPONENTS = ("mid_move", "spread", "slippage", "fees", "funding", "net")


def after(lookup, target):
    """First usable post-request observation, never search past a shallow book."""
    first = (target // SLOT_MS + 1) * SLOT_MS
    for at in (first, first + SLOT_MS):
        q = lookup(at)
        if q and q.at == at and q.fresh() and min(q.received_ms, q.venue_ms) > target:
            return q
    return None


def price(entry, exit_, side, funds):
    if entry is None:
        return {"state": "missing_entry"}
    start, opening_depth = (entry.ask, entry.ask_usd) if side == 1 else (entry.bid, entry.bid_usd)
    fee = FEE_BPS / 10_000
    # Equal quantity across cost scenarios, capped including the worst opening fill.
    qty = BUDGET / (start * (1 + max(SLIPPAGE_BPS.values()) / 10_000) * (1 + fee))
    if opening_depth < qty * start:
        return {"state": "missed_entry_depth"}
    if exit_ is None:
        return {"state": "missing_exit"}
    close, exit_depth = (exit_.bid, exit_.bid_usd) if side == 1 else (exit_.ask, exit_.ask_usd)
    if exit_depth < qty * close:
        return {"state": "unmeasured_exit_depth"}
    # Quotes straddling settlement cannot establish the hour on which a fill occurred.
    if any(q.received_ms // HOUR != q.at // HOUR for q in (entry, exit_)):
        return {"state": "ambiguous_funding_boundary"}
    hours = range((entry.at // HOUR + 1) * HOUR, exit_.at + 1, HOUR)
    if any(h not in funds or not isfinite(funds[h]) for h in hours):
        return {"state": "missing_funding"}
    funding = qty * side * fsum(funds[h] for h in hours)
    mid_move = qty * side * (exit_.mid - entry.mid)
    spread = qty * ((entry.ask - entry.bid) + (exit_.ask - exit_.bid)) / 2
    out = {"state": "priced", "entry_ms": entry.at, "exit_ms": exit_.at}
    for label, bps in SLIPPAGE_BPS.items():
        impact = bps / 10_000
        slippage = qty * (start + close) * impact
        fees = qty * fee * (start * (1 + side * impact) + close * (1 - side * impact))
        out[label] = {"mid_move": mid_move, "spread": spread, "slippage": slippage,
                      "fees": fees, "funding": funding, "net": mid_move - spread - slippage - fees - funding}
    return out


def totals(events, arm, scenario):
    if not events:
        return None
    values = [row[arm][scenario] for row in events]
    return {**{field: fsum(v[field] for v in values) for field in COMPONENTS},
            "wins": sum(v["net"] > 0 for v in values)}


def compare(events):
    paired = [row for row in events if all(row[arm]["state"] == "priced" for arm in DELAYS)]
    summary = {"candidates": len(events), "matched": len(paired), "coverage": {}, "matched_usd": {}}
    for arm in DELAYS:
        summary["coverage"][arm] = dict(Counter(row[arm]["state"] for row in events))
    for cost in SLIPPAGE_BPS:
        both = {arm: totals(paired, arm, cost) for arm in DELAYS}
        both["delayed_minus_immediate"] = both["wait_60s"]["net"] - both["immediate"]["net"] if paired else None
        summary["matched_usd"][cost] = both
    return summary


def replay(entries, lookup, funding):
    groups = defaultdict(list)
    events = []
    for row in entries:
        symbol, sign, stamp = row["coin"], row["side"], row["opened_ms"]
        if sign not in ("long", "short") or symbol not in ("BTC", "ETH"):
            raise ValueError("unrecognized paper entry")
        def book(at):
            return lookup(symbol, at)
        exit_ = after(book, stamp + HORIZON)
        result = {**row, **{label: price(after(book, stamp + delay), exit_, 1 if sign == "long" else -1,
                                         funding[symbol]) for label, delay in DELAYS.items()}}
        groups[(symbol, row["strategy"], sign)].append(result)
        events.append(result)
    return {"all": compare(events), "by_group": {":".join(k): compare(v) for k, v in groups.items()},
            "events": events, "paper_approved": False, "live_approved": False}
