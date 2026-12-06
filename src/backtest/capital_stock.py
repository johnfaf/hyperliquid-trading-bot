"""Long-only sector-relative recovery against a same-window SPY proxy."""

from dataclasses import dataclass
from math import isfinite

from src.backtest.capital_shadow_book import SLEEVE, STRESS_BPS, Outcome, ShadowBook


SECTORS = ("XLE", "XLF", "XLI", "XLK", "XLP", "XLV")
TICKERS = (*SECTORS, "SPY")
HOLD_SESSIONS = 3
ENTRY_OFFSET_MS = 300_000
SPY_SELLOFF_RATIO = .99
SPY_RECOVERY_RATIO = 1.0025


@dataclass(frozen=True)
class Session:
    day: str
    opens: int
    closes: int
    prices: dict[str, float]
    actions: frozenset[str]


@dataclass(frozen=True)
class Quote:
    at: int
    bid: float
    ask: float
    bid_size: float
    ask_size: float

    def valid(self, at):
        return (
            at < self.at <= at + 30_000
            and all(isfinite(v) and v > 0 for v in (self.bid, self.ask, self.bid_size, self.ask_size))
            and self.ask >= self.bid
        )


def stock_trade(symbol, entry_at, exit_at, quotes):
    a, b = quotes(symbol, entry_at), quotes(symbol, exit_at)
    if not a or not a.valid(entry_at):
        return Outcome("unmeasured", "entry_quote_unavailable")
    if a.ask * a.ask_size < SLEEVE or (a.ask / a.bid - 1) * 10_000 > 20:
        return Outcome("no_fill", "entry_spread_or_depth")
    qty = SLEEVE / a.ask
    if not b or not b.valid(exit_at) or b.bid_size < qty:
        return Outcome("unmeasured", "exit_quote_unavailable")
    net = qty * (b.bid - a.ask)
    return Outcome("filled", "sip_bid_ask_proxy", net, net - qty * (b.bid + a.ask) * STRESS_BPS / 20_000, a.at, b.at)


def relative_strength(sessions, quotes, start, end):
    if any(a.closes >= b.opens or a.day >= b.day for a, b in zip(sessions, sessions[1:])):
        raise ValueError("calendar must be in ascending, non-overlapping order")
    book = ShadowBook("relative_strength", "spy_on_same_dates")
    coverage = {"sessions": 0, "unusable_sessions": 0, "market_selloffs": 0, "signals": 0}
    for i, day in enumerate(sessions[1:], 1):
        if not start <= day.day < end:
            continue
        coverage["sessions"] += 1
        previous = sessions[i - 1]
        if any(s not in day.prices or s not in previous.prices for s in TICKERS) or "SPY" in day.actions:
            coverage["unusable_sessions"] += 1
            continue
        spy_move = day.prices["SPY"] / previous.prices["SPY"] - 1
        if spy_move > -.01:
            continue
        coverage["market_selloffs"] += 1
        scores = [(day.prices[s] / previous.prices[s] - 1 - spy_move, s) for s in SECTORS if s not in day.actions]
        if not scores:
            coverage["unusable_sessions"] += 1
            continue
        residual, symbol = min(scores, key=lambda a: (-a[0], a[1]))
        if residual < .0075:
            continue
        coverage["signals"] += 1
        entry_index, exit_index = i + 1, i + 1 + HOLD_SESSIONS
        if exit_index >= len(sessions) or sessions[exit_index].day >= end:
            coverage["window_end_censored"] = coverage.get("window_end_censored", 0) + 1
            # The signal is real, but the cutoff must not silently turn it into a win or skip.
            def unscored():
                return {arm: Outcome("unmeasured", "exit_outside_window")
                        for arm in ("relative_strength", "spy_on_same_dates")}
            book.add(day.closes, day.closes + 86_400_000, symbol, unscored)
            continue
        a = sessions[entry_index].opens + ENTRY_OFFSET_MS
        b = sessions[exit_index].opens + ENTRY_OFFSET_MS

        def arms():
            actions = set().union(*(s.actions for s in sessions[entry_index + 1:exit_index + 1]))
            if actions & {symbol, "SPY"}:
                return {arm: Outcome("unmeasured", "corporate_action_cash_not_modeled")
                        for arm in ("relative_strength", "spy_on_same_dates")}
            return {"relative_strength": stock_trade(symbol, a, b, quotes),
                    "spy_on_same_dates": stock_trade("SPY", a, b, quotes)}

        book.add(day.closes, b + 30_000, symbol, arms)
    return {**book.report(), "coverage": coverage}


def spy_recovery(sessions, quotes, start, end):
    """After a SPY down day, compare next open with a next-close recovery trigger."""
    book = ShadowBook("buy_next_session", "wait_for_recovery")
    signals = 0
    for i in range(1, len(sessions)):
        day, previous = sessions[i], sessions[i - 1]
        if (not start <= day.day < end or "SPY" in day.actions or "SPY" not in day.prices
                or "SPY" not in previous.prices or day.prices["SPY"] > SPY_SELLOFF_RATIO * previous.prices["SPY"]):
            continue
        signals += 1
        j = i + 1 + HOLD_SESSIONS
        if j >= len(sessions) or sessions[j].day >= end:
            def censored():
                return {arm: Outcome("unmeasured", "exit_outside_window")
                        for arm in ("buy_next_session", "wait_for_recovery")}
            book.add(day.closes, day.closes + 86_400_000, "SPY selloff", censored)
            continue
        next_day = sessions[i + 1]
        entry = next_day.opens + ENTRY_OFFSET_MS
        delayed_entry = sessions[i + 2].opens + ENTRY_OFFSET_MS
        exit_at = sessions[j].opens + ENTRY_OFFSET_MS

        def arms():
            if any("SPY" in s.actions for s in sessions[i + 2:j + 1]):
                missed = Outcome("unmeasured", "corporate_action_cash_not_modeled")
                return {"buy_next_session": missed, "wait_for_recovery": missed}
            immediate = stock_trade("SPY", entry, exit_at, quotes)
            if "SPY" in next_day.actions or "SPY" not in next_day.prices:
                delayed = Outcome("unmeasured", "next_close_not_verified")
            elif next_day.prices["SPY"] < SPY_RECOVERY_RATIO * day.prices["SPY"]:
                delayed = Outcome("skip", "next_close_did_not_recover")
            else:
                delayed = stock_trade("SPY", delayed_entry, exit_at, quotes)
            return {"buy_next_session": immediate, "wait_for_recovery": delayed}

        book.add(day.closes, exit_at + 30_000, "SPY selloff", arms)
    return {**book.report(), "selloff_signals": signals}
