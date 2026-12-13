"""Fixed, offline BTC short entry comparisons. No execution or model updates."""
from collections import Counter
from dataclasses import dataclass
from math import floor, fsum, isfinite

from src.backtest.btc_reclaim import Quote
from src.backtest.paper_execution_cost import (
    BUDGET, COMPONENTS, FEE_BPS, HORIZON, HOUR, SLIPPAGE_BPS, SLOT_MS, after, price,
)

MINUTE = 60_000
DAY = 24 * HOUR
MAKER_FEE = 1.5
DELAY = MINUTE
TTL = MINUTE
SETTLE_LAG = 2_000
RULES = ("immediate", "wait_60s", "sell_pressure", "failed_bounce", "post_only", "pressure_post_only")
CASH_STATES = {"skip", "post_rejected", "expired"}
DROP_BPS = 2 * (FEE_BPS + SLIPPAGE_BPS["stress"])


@dataclass(frozen=True)
class Frame(Quote):
    buy: float
    sell: float


def available_at(t):
    # Allow the collector to close the five-second bucket before reading it.
    return (t - SETTLE_LAG) // SLOT_MS * SLOT_MS


def market_signal(book, t):
    """Independent market screen, not a reconstruction of paper approvals."""
    end = available_at(t)
    a, b = book(end - HORIZON), book(end)
    if not a or not b or not a.fresh() or not b.fresh() or a.session != b.session:
        return None
    return 10_000 * (1 - b.mid / a.mid) >= DROP_BPS


def classify(book, t):
    last = available_at(t + DELAY)
    history = [book(at) for at in range(last - MINUTE, last + SLOT_MS, SLOT_MS)]
    if (any(not q or not q.fresh() or not all(isfinite(v) and v >= 0 for v in (q.buy, q.sell))
            for q in history) or len({q.session for q in history}) != 1):
        return None
    first, final = history[0], history[-1]
    peak = max(q.mid for q in history[1:-1])
    bought = fsum(q.buy for q in history[1:])
    sold = fsum(q.sell for q in history[1:])
    share = sold / (sold + bought) if sold + bought else None
    fall = 10_000 * (1 - final.mid / first.mid)
    bounce = 10_000 * (peak / first.mid - 1)
    rejection = 10_000 * (1 - final.mid / peak)
    return {"as_of": last, "sell_share": share, "fall_bps": fall, "spread_bps": final.spread,
            "bounce_bps": bounce, "rejection_bps": rejection,
            "sell_pressure": final.spread <= 1 and fall >= 2 and share is not None and share >= .60,
            "failed_bounce": final.spread <= 1 and bounce >= 2 and rejection >= 2}


def passive_qty(limit, equity=None):
    if equity is None:
        # Reproduce the original fixed-notional discovery study exactly.
        return BUDGET / (limit * (1 + MAKER_FEE / 1e4))
    if not isfinite(equity) or equity < 0 or not isfinite(limit) or limit <= 0:
        raise ValueError("invalid BTC shadow balance or limit")
    return floor(equity / (limit * (1 + MAKER_FEE / 1e4)) * 100_000) / 100_000


def post(book, target, *, equity=None):
    """Quote-through proxy only. No queue credit, chasing, fallback or touch fills."""
    reference = book(available_at(target))
    if not reference or not reference.fresh():
        return "missing_reference", None, None
    limit = reference.ask
    qty = passive_qty(limit, equity)
    if not qty:
        return "insufficient_equity", None, None
    resting = False
    for at in range((target // SLOT_MS + 1) * SLOT_MS, target + TTL + 1, SLOT_MS):
        q = book(at)
        if not q or not q.fresh() or q.session != reference.session:
            return "missing_post_path", None, None
        if min(q.venue_ms, q.received_ms) <= target:
            if resting:
                return "missing_post_path", None, None
            continue
        if not resting:
            if q.bid >= limit:
                return "post_rejected", None, None
            resting = True
        elif q.bid > limit * 1.0001 and q.bid_usd / q.bid >= qty:
            if at // HOUR != target // HOUR:
                return "ambiguous_funding_boundary", None, None
            return "filled_proxy", q, reference
    return ("expired" if resting else "missing_post_path"), None, None


def passive_price(order, leave, funds, *, equity=None):
    state, fill, reference = order
    if state != "filled_proxy":
        return {"state": state}
    if not leave:
        return {"state": "missing_exit"}
    if leave.received_ms // HOUR != leave.at // HOUR:
        return {"state": "ambiguous_funding_boundary"}
    limit = reference.ask
    qty = passive_qty(limit, equity)
    if leave.ask_usd < qty * leave.ask:
        return {"state": "unmeasured_exit_depth"}
    hours = range((fill.at // HOUR + 1) * HOUR, leave.at + 1, HOUR)
    if any(h not in funds or not isfinite(funds[h]) for h in hours):
        return {"state": "missing_funding"}
    funding = -qty * fsum(funds[h] for h in hours)
    # Reference-mid attribution includes the signed spread captured on entry.
    gross = qty * (reference.mid - leave.mid)
    spread = qty * (reference.mid - limit + leave.ask - leave.mid)
    out = {"state": "priced", "entry_ms": fill.at, "exit_ms": leave.at, "limit": limit}
    for mode, bps in SLIPPAGE_BPS.items():
        slip = leave.ask * bps / 1e4
        fees = qty * (limit * MAKER_FEE + (leave.ask + slip) * FEE_BPS) / 1e4
        out[mode] = {"mid_move": gross, "spread": spread, "slippage": qty * slip, "fees": fees,
                     "funding": funding, "net": gross - spread - qty * slip - fees - funding}
    return out


def event(book, funds, t):
    filters = classify(book, t)
    immediate, delayed = after(book, t), after(book, t + DELAY)
    passive = post(book, t + DELAY)
    exit_ = after(book, t + HORIZON)
    taker = price(delayed, exit_, -1, funds)
    maker = passive_price(passive, exit_, funds)

    def select(key, trade):
        if filters is None:
            return {"state": "missing_filter"}
        return trade if filters[key] else {"state": "skip"}

    return {"at": t, "features": filters, "immediate": price(immediate, exit_, -1, funds),
            "wait_60s": taker, "sell_pressure": select("sell_pressure", taker),
            "failed_bounce": select("failed_bounce", taker), "post_only": maker,
            "pressure_post_only": select("sell_pressure", maker)}


def summarize(events):
    # Same denominator for every policy. Missing records are not zero-return abstentions.
    matched = [e for e in events if all(e[k]["state"] == "priced" for k in RULES[:2])
               and all(e[k]["state"] in CASH_STATES | {"priced"} for k in RULES[2:])]
    summaries = {}
    for key in RULES:
        priced = [e for e in matched if e[key]["state"] == "priced"]
        missed = [e["wait_60s"]["stress"]["net"] for e in matched if e[key]["state"] in CASH_STATES]
        item = {"all_states": dict(Counter(e[key]["state"] for e in events)), "filled": len(priced),
                "skips": len(missed), "missed_wins_usd": fsum(max(n, 0.) for n in missed),
                "avoided_losses_usd": fsum(max(-n, 0.) for n in missed)}
        for mode in SLIPPAGE_BPS:
            if not matched:
                item[mode] = None
                continue
            outcomes = [e[key][mode] for e in priced]
            totals = {k: fsum(v[k] for v in outcomes) for k in COMPONENTS}
            pnl = [v["net"] for v in outcomes]
            # Separate changing which signals trade from changing how they execute.
            same = [e["wait_60s"][mode] for e in priced]
            matched_wait = fsum(e["wait_60s"][mode]["net"] for e in matched)
            retained = fsum(v["net"] for v in same)
            totals.update(wins=sum(v > 0 for v in pnl), without_best=totals["net"] - max([0., *pnl]),
                          per_opportunity=totals["net"] / len(matched),
                          lift_vs_wait=totals["net"] - matched_wait,
                          selection_effect=retained - matched_wait, execution_effect=totals["net"] - retained,
                          fee_saving_same_entries=fsum(v["fees"] for v in same) - totals["fees"],
                          zero_fee_net=totals["net"] + totals["fees"])
            item[mode] = totals
        summaries[key] = item
    return {"candidates": len(events), "matched": len(matched), "cash_usd": 0. if matched else None,
            "days": len({e["at"] // DAY for e in matched}), "policies": summaries}
