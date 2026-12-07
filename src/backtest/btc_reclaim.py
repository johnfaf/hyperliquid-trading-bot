"""Pair a frozen BTC reclaim with continuation and cash on the same two-hour exposure."""

from collections import Counter, deque
from dataclasses import dataclass
from math import fsum, isfinite
from statistics import median

from src.backtest.candle_entry_replay import block_intervals
from src.signals.flow_absorption import MINUTE_MS as MINUTE, SLOT_MS as SLOT

HOUR = 60 * MINUTE
DAY = 24 * HOUR
RULE = {
    "id": "btc-reclaim-two-hour-v1", "shock_minutes": 15, "shock_bps": 50,
    "reclaim_bps": 2, "confirmation_minutes": 45, "spread_bps": 3,
    "spread_vs_prior_median": 1.5, "hold_ms": 2 * HOUR, "max_quote_age_ms": 3000,
    "notional_cap_usd": 75, "fee_bps": 4.5, "slippage_bps": {"base": 1, "stress": 4},
    "forward_days": 35, "min_pairs": 30, "min_days": 10, "min_coverage": .90,
}
WARMUP = (RULE["shock_minutes"] + 1) * MINUTE


@dataclass(frozen=True)
class Quote:
    at: int
    session: str
    bid: float
    ask: float
    bid_usd: float
    ask_usd: float
    venue_ms: int
    received_ms: int

    @property
    def mid(self):
        return (self.bid + self.ask) / 2

    @property
    def spread(self):
        return 10_000 * (self.ask - self.bid) / self.mid

    def fresh(self):
        age = RULE["max_quote_age_ms"]
        return (bool(self.session) and self.at % SLOT == 0
                and self.at - age <= self.received_ms < self.at
                and self.at - age <= self.venue_ms <= min(self.at, self.received_ms + 500)
                and all(isfinite(x) and 0 < x <= 1e12 for x in (self.bid, self.ask, self.bid_usd, self.ask_usd))
                and self.bid < self.ask)


@dataclass(frozen=True)
class Shock:
    at: int
    side: int
    anchor: float
    spread_limit: float
    bps: float


@dataclass(frozen=True)
class Candidate:
    shock: Shock
    decision: Quote

    @property
    def entry(self):
        return self.decision.at + SLOT

    @property
    def exit(self):
        return self.entry + RULE["hold_ms"]


def candidates(quotes, start, end):
    """Choose events and reserve windows before looking up labels or funding."""
    past = deque(maxlen=RULE["shock_minutes"] + 2)
    counts, rows = Counter(), []
    last = pending = None
    reserved_until = start - 1
    for q in quotes:
        if q.at % MINUTE or not start - WARMUP <= q.at < end or (last and q.at <= last.at):
            raise ValueError("expected unique chronological minute frames inside the study window")
        if not q.fresh() or (last and (q.at != last.at + MINUTE or q.session != last.session)):
            if pending:
                counts["interrupted_shocks"] += 1
            pending = None
            past.clear()
        last = q
        if not q.fresh():
            continue
        past.append(q)
        if q.at < start:
            continue
        counts["ready_minutes"] += 1
        if q.at <= reserved_until:
            counts["reserved_minutes"] += 1
            continue
        if pending:
            if q.at > pending.at + RULE["confirmation_minutes"] * MINUTE:
                counts["expired_shocks"] += 1
                pending = None
            elif (-pending.side * 10_000 * (q.mid / pending.anchor - 1) >= RULE["reclaim_bps"]
                  and q.spread <= pending.spread_limit):
                event = Candidate(pending, q)
                pending = None
                counts["confirmed"] += 1
                if event.exit < end:
                    rows.append(event)
                    reserved_until = event.exit
                else:
                    counts["outside_window"] += 1
                continue
        if pending or len(past) < past.maxlen:
            continue
        move = 10_000 * (q.mid / past[1].mid - 1)
        previous = 10_000 * (past[-2].mid / past[0].mid - 1)
        side = 1 if move > 0 else -1
        if side * move >= RULE["shock_bps"] > side * previous:
            spread_limit = min(RULE["spread_bps"], RULE["spread_vs_prior_median"]
                               * median(p.spread for p in list(past)[1:-1]))
            pending = Shock(q.at, side, past[1].mid, spread_limit, move)
            counts["shocks"] += 1
    if pending:
        counts["pending_at_cutoff"] += 1
    return rows, counts


def paired_net(event, entry, exit_, funding):
    if (entry is None or exit_ is None or entry.at != event.entry or exit_.at != event.exit
            or not entry.fresh() or not exit_.fresh() or entry.session != event.decision.session
            or entry.received_ms <= event.decision.at or exit_.received_ms <= event.exit - SLOT):
        return None, "quote_missing_or_stale"
    settles = list(range((entry.at // HOUR + 1) * HOUR, exit_.at + 1, HOUR))
    if any(h not in funding or not isfinite(funding[h]) for h in settles):
        return None, "funding_unmeasured"
    unit_funding = fsum(funding[h] for h in settles)
    fee = RULE["fee_bps"] / 10_000
    out = {}
    for cost, bps in RULE["slippage_bps"].items():
        row, impact = {"cash": 0.}, bps / 10_000
        for arm, side in (("reversal", -event.shock.side), ("continuation", event.shock.side)):
            a, b, adepth, bdepth = ((entry.ask, exit_.bid, entry.ask_usd, exit_.bid_usd) if side > 0
                                   else (entry.bid, exit_.ask, entry.bid_usd, exit_.ask_usd))
            fill_a, fill_b = a * (1 + side * impact), b * (1 - side * impact)
            qty = RULE["notional_cap_usd"] / (fill_a * (1 + fee))
            if min(adepth / a, bdepth / b) < qty:
                return None, "insufficient_quoted_depth"
            row[arm] = qty * (side * (fill_b - fill_a - unit_funding) - fee * (fill_a + fill_b))
        out[cost] = row
    return out, None


def summarize(rows, *, start, end, counts, forward_complete):
    arms = ("reversal", "continuation", "cash")
    outcomes = {}
    for cost in RULE["slippage_bps"]:
        outcomes[cost] = {}
        for arm in arms:
            values = [r["net"][cost][arm] for r in rows]
            outcomes[cost][arm] = {"usd": fsum(values), "wins": sum(v > 0 for v in values),
                                   "without_best_usd": fsum(values) - max([0., *values])} if values else None
    bands = block_intervals([{"t": r["decision_ms"], "adverse": r["net"]["stress"]["reversal"],
                             "control_adverse": r["net"]["stress"]["continuation"]} for r in rows])
    days = len({r["decision_ms"] // DAY for r in rows})
    slots = (end - start) // MINUTE
    board_coverage = counts["ready_minutes"] / slots if slots else None
    priced = len(rows)
    eligible = counts["confirmed"] - counts["outside_window"]
    price_coverage = priced / eligible if eligible else None
    ready = (priced >= RULE["min_pairs"] and days >= RULE["min_days"] and bands is not None
             and min(board_coverage or 0., price_coverage or 0.) >= RULE["min_coverage"])
    state = "insufficient_evidence"
    if ready:
        stress = outcomes["stress"]["reversal"]
        state = ("review_only" if (stress["without_best_usd"] > 0 and all(b[0] > 0 for b in bands.values()))
                 else "failed_screen")
    return {"pairs": priced, "days": days, "minute_coverage": board_coverage, "pair_coverage": price_coverage,
            "counts": dict(counts), "outcomes": outcomes, "stress_intervals_usd_per_pair": bands,
            "state": state if forward_complete else "historical_diagnostic_only",
            "paper_approved": False, "live_approved": False}
