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
SPOT_STEP = 5 * MIN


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


@dataclass(frozen=True)
class Motion:
    spot_a: float
    spot_b: float
    perp: float
    spot_disagreement: float
    spread_bps: float
    recovered_depth: bool

    @property
    def broad(self):
        return (self.spot_a + self.spot_b) / 2

    @property
    def residual(self):
        return self.perp - self.broad


def market_motion(frames, spot_a, spot_b, at):
    p, old, recent = (mark(frames, at - t) for t in (0, 15 * MIN, 5 * MIN))
    spot = (spot_a.get(at), spot_b.get(at), spot_a.get(at - 15 * MIN), spot_b.get(at - 15 * MIN))
    if None in (p, old, recent, *spot) or min(spot) <= 0 or not all(isfinite(v) for v in spot):
        return None
    sa, sb, oa, ob = spot
    return Motion(sa / oa - 1, sb / ob - 1, p.mid / old.mid - 1, abs(sa / sb - 1),
                  p.spread_bps, p.depth >= recent.depth)


def fade_setup(motion, current_oi, prior_oi):
    if abs(motion.residual) < .003 or motion.spread_bps > 3:
        return 0, False
    valid_oi = bool(current_oi and prior_oi and current_oi[0] > prior_oi[0] and prior_oi[1] > 0)
    confirmed = (current_oi[1] <= .9975 * prior_oi[1] and abs(motion.broad) <= .0015
                 and motion.spot_disagreement <= .0015 and motion.recovered_depth) if valid_oi else None
    return (-1 if motion.residual > 0 else 1), confirmed


def continuation_side(motion):
    if (motion.spread_bps > 3 or motion.spot_disagreement > .0015
            or abs(motion.residual) > .0015 or not motion.recovered_depth):
        return 0
    for side in (1, -1):
        if min(side * motion.spot_a, side * motion.spot_b) >= .003 and side * motion.perp >= .002:
            return side
    return 0


def motion_comparison(frames, spot_a, spot_b, interest, funding, start, end, *, continuation=False):
    """Compare a raw dislocation fade with a narrower confirmation policy."""
    names = ("follow", "fade_same_move") if continuation else ("dislocation_only", "confirmed")
    book = ShadowBook(*names)
    coverage = {"decision_slots": 0, "usable_spot_and_perp": 0, "oi_available_at_signal": 0}
    # Historical spot bars are assigned a fixed one-minute publication delay.
    first = ((start + SPOT_STEP - 1) // SPOT_STEP) * SPOT_STEP + MIN
    for at in range(first, end - HOUR - QUOTE_BUDGET, SPOT_STEP):
        coverage["decision_slots"] += 1
        motion = market_motion(frames, spot_a, spot_b, at)
        if motion is None:
            continue
        coverage["usable_spot_and_perp"] += 1
        if continuation:
            side, confirmed = continuation_side(motion), None
        else:
            side, confirmed = fade_setup(motion, interest.before(at, 75 * MIN),
                                         interest.before(at - HOUR, 75 * MIN))
            if side:
                coverage["oi_available_at_signal"] += confirmed is not None
        if not side:
            continue

        def arms():
            entry, exit_ = frames.after(at, QUOTE_BUDGET), frames.after(at + HOUR, QUOTE_BUDGET)
            result = trade(entry, exit_, side, funding)
            if continuation:
                return {"follow": result, "fade_same_move": trade(entry, exit_, -side, funding)}
            narrow = (result if confirmed else Outcome("skip", "confirmation_not_met") if confirmed is False
                      else Outcome("unmeasured", "as_of_open_interest_unavailable"))
            return {"dislocation_only": result, "confirmed": narrow}

        book.add(at, at + HOUR + QUOTE_BUDGET, f"BTC {'short' if side < 0 else 'long'}", arms)
    return {**book.report(), "coverage": coverage}


def dislocation(frames, spot_a, spot_b, interest, funding, start, end):
    return motion_comparison(frames, spot_a, spot_b, interest, funding, start, end)
