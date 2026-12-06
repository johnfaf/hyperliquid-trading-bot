"""Fixed BTC benchmark, exit, and perp/spot dislocation research protocols."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from math import fsum, isfinite

from src.backtest.capital_shadow_book import SLEEVE, STRESS_BPS, Outcome, ShadowBook
from src.trading.paper_funding import HOUR, hours_between

MIN = 60_000
DAY = 24 * HOUR
BTC_HOLD = 8 * HOUR
QUOTE_BUDGET = 15_000


@dataclass(frozen=True)
class BookFrame:
    at: int
    bid: float
    ask: float
    bid_usd: float
    ask_usd: float
    depth: float

    @property
    def mid(self):
        return (self.bid + self.ask) / 2

    @property
    def spread_bps(self):
        return 10_000 * (self.ask - self.bid) / self.mid

    def fill(self, side, notional):
        price, depth = (self.ask, self.ask_usd) if side == 1 else (self.bid, self.bid_usd)
        return price if depth >= notional else None


class Series:
    def __init__(self, values):
        self.values = values
        self.times = sorted(values)

    def before(self, at, tolerance):
        i = bisect_right(self.times, at) - 1
        if i >= 0 and at - self.times[i] <= tolerance:
            return self.times[i], self.values[self.times[i]]
        return None

    def after(self, at, tolerance):
        i = bisect_right(self.times, at)
        if i < len(self.times) and self.times[i] - at <= tolerance:
            return self.values[self.times[i]]
        return None


def trade(entry, exit_, side, funding):
    if entry is None:
        return Outcome("unmeasured", "entry_book_unavailable")
    price = entry.fill(side, SLEEVE)
    if price is None:
        return Outcome("no_fill", "entry_top_depth_too_small")
    if exit_ is None or exit_.at <= entry.at:
        return Outcome("unmeasured", "exit_book_unavailable")
    units = SLEEVE / price
    target = exit_.ask if side == -1 else exit_.bid
    realised = exit_.fill(-side, units * target)
    if realised is None:
        return Outcome("unmeasured", "exit_top_depth_too_small")
    hours = hours_between(entry.at, exit_.at)
    if hours is None or any(h not in funding for h in hours):
        return Outcome("unmeasured", "settled_funding_unavailable")
    cost = fsum(funding[h] * units * side for h in hours)
    turnover = units * (price + realised)
    net = side * units * (realised - price) - turnover * .00045 - cost
    return Outcome("filled", "quoted_taker_proxy", net, net - turnover * STRESS_BPS / 20_000, entry.at, exit_.at)


def mark(frames, at):
    data = frames.before(at, QUOTE_BUDGET)
    return data[1] if data else None


def backdrop(frames, at):
    samples = [mark(frames, at - h * HOUR) for h in range(4, -1, -1)]
    if any(s is None for s in samples):
        return None
    prices = [s.mid for s in samples]
    trend = (prices[-1] - prices[0]) / prices[0]
    amplitude = (max(prices) - min(prices)) / prices[0]
    return (int(trend > .001) - int(trend < -.001), 0 if amplitude < .006 else 1 if amplitude < .015 else 2)


def trailed_exit(frames, entry, end):
    # Fixed 0.75% initial stop. After one risk unit of favorable movement,
    # trail by one risk unit, and price a trigger on the subsequent book.
    risk = .0075 * entry.bid
    low, stop, previous = entry.bid, entry.bid + risk, entry.at
    for i in range(bisect_right(frames.times, entry.at), bisect_right(frames.times, end)):
        frame = frames.values[frames.times[i]]
        if frame.at - previous > QUOTE_BUDGET:
            return None
        if frame.ask >= stop:
            return frames.after(frame.at, QUOTE_BUDGET)
        low = min(low, frame.ask)
        if low <= entry.bid - risk:
            stop = min(stop, low + risk)
        previous = frame.at
    return frames.after(end, QUOTE_BUDGET) if end - previous <= QUOTE_BUDGET else None


def btc_comparisons(frames, funding, receipts, start, end, signal_times=None):
    """Match prior non-signal exposures before seeing their trade outcomes."""
    entries = ShadowBook("verified_signal", "matched_short")
    exits = ShadowBook("fixed_exit", "fixed_risk_trail")
    candidates = sorted(receipts, key=lambda r: (r[0], r[1]))
    all_signals = sorted(set(signal_times if signal_times is not None else (row[0] for row in candidates)))
    controls = []
    compared = set()
    for at, label, opened in candidates:
        if at in compared or not start <= at < end:
            continue
        compared.add(at)
        through = at + BTC_HOLD + QUOTE_BUDGET

        def entry_arms():
            if through >= end:
                return {arm: Outcome("unmeasured", "exit_outside_window")
                        for arm in ("verified_signal", "matched_short")}
            shape = backdrop(frames, at)
            matched = None
            for day in range(1, 31):
                t = at - day * DAY
                if t < start or shape is None:
                    break
                if t + BTC_HOLD + QUOTE_BUDGET >= at:
                    continue
                if any(a < t + BTC_HOLD + QUOTE_BUDGET and t < b for a, b in controls):
                    continue
                i = bisect_left(all_signals, t - BTC_HOLD)
                if i < len(all_signals) and all_signals[i] <= t + BTC_HOLD:
                    continue
                if backdrop(frames, t) == shape:
                    matched = t
                    controls.append((t, t + BTC_HOLD + QUOTE_BUDGET))
                    break
            signal = trade(frames.after(at, QUOTE_BUDGET), frames.after(at + BTC_HOLD, QUOTE_BUDGET), -1, funding)
            control = (Outcome("unmatched", "no_prior_comparable_window") if matched is None else
                       trade(frames.after(matched, QUOTE_BUDGET), frames.after(matched + BTC_HOLD, QUOTE_BUDGET), -1, funding))
            return {"verified_signal": signal, "matched_short": control}

        entries.add(at, through, label, entry_arms)

        def exit_arms():
            if opened + BTC_HOLD + QUOTE_BUDGET >= end:
                return {arm: Outcome("unmeasured", "exit_outside_window")
                        for arm in ("fixed_exit", "fixed_risk_trail")}
            entry = frames.after(opened, QUOTE_BUDGET)
            return {
                "fixed_exit": trade(entry, frames.after(opened + BTC_HOLD, QUOTE_BUDGET), -1, funding),
                "fixed_risk_trail": trade(entry, trailed_exit(frames, entry, opened + BTC_HOLD) if entry else None,
                                         -1, funding),
            }

        exits.add(at, opened + BTC_HOLD + QUOTE_BUDGET, label, exit_arms)
    return entries.report(), exits.report()


def dislocation(frames, spot_a, spot_b, interest, funding, start, end):
    """Compare a raw dislocation fade with a narrower confirmation policy."""
    book = ShadowBook("dislocation_only", "confirmed")
    coverage = {"decision_slots": 0, "usable_spot_and_perp": 0, "oi_available_at_signal": 0}
    step = 5 * MIN
    # Historical spot bars are assigned a fixed one-minute publication delay.
    first = ((start + step - 1) // step) * step + MIN
    for at in range(first, end - HOUR - QUOTE_BUDGET, step):
        coverage["decision_slots"] += 1
        p, old, recent = (mark(frames, at - t) for t in (0, 15 * MIN, 5 * MIN))
        spot = (spot_a.get(at), spot_b.get(at), spot_a.get(at - 15 * MIN), spot_b.get(at - 15 * MIN))
        if None in (p, old, recent, *spot) or min(spot) <= 0 or not all(isfinite(v) for v in spot):
            continue
        coverage["usable_spot_and_perp"] += 1
        sa, sb, oa, ob = spot
        broad = ((sa / oa - 1) + (sb / ob - 1)) / 2
        residual = p.mid / old.mid - 1 - broad
        if abs(residual) < .003 or p.spread_bps > 3:
            continue
        current_oi, prior_oi = interest.before(at, 75 * MIN), interest.before(at - HOUR, 75 * MIN)
        valid_oi = bool(current_oi and prior_oi and current_oi[0] > prior_oi[0] and prior_oi[1] > 0)
        coverage["oi_available_at_signal"] += valid_oi
        confirmed = (valid_oi and current_oi[1] <= .9975 * prior_oi[1] and abs(broad) <= .0015
                     and abs(sa / sb - 1) <= .0015 and p.depth >= recent.depth)
        side = -1 if residual > 0 else 1

        def arms():
            result = trade(frames.after(at, QUOTE_BUDGET), frames.after(at + HOUR, QUOTE_BUDGET), side, funding)
            narrow = (result if confirmed else Outcome("skip", "confirmation_not_met") if valid_oi
                      else Outcome("unmeasured", "as_of_open_interest_unavailable"))
            return {"dislocation_only": result, "confirmed": narrow}

        book.add(at, at + HOUR + QUOTE_BUDGET, f"BTC {'short' if side < 0 else 'long'}", arms)
    return {**book.report(), "coverage": coverage}
