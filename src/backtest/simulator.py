"""The one market simulator.  Agents, candle strategies and sweeps are all priced here.

The rules that keep a result honest:

* An ``Order`` carries the time its signal became known, i.e. the close of the
  bar that produced it.  It fills at the open of the first later execution bar.
* Exits are walked on the finest bars supplied.  If stop and target are both
  touched inside one bar, the stop wins.  A gap through the stop fills at the
  open, not at the stop.
* A trailing or break-even stop moves on a bar's close and applies from the next
  bar, because the order of the high and low inside a bar is unknown.
* Every fill pays the taker fee and slippage.  Funding is signed: with a positive
  rate longs pay and shorts receive.  Where no funding history is supplied, both
  sides are charged an assumed rate and the result says so.
* All coins share one account, with limits on positions and exposure.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
_CHUNK = 256
_AT_OPEN = frozenset({"time_limit", "signal_reverse"})   # Exits that happen at a bar's open


@dataclass(frozen=True)
class Costs:
    """Per-side trading costs, in basis points of notional."""
    fee_bps: float = 4.5            # Hyperliquid base taker fee
    slippage_bps: float = 3.0
    assumed_funding_bps_8h: float = 1.0   # Charged to both sides where funding is unknown

    def scaled(self, factor: float) -> "Costs":
        return replace(self, fee_bps=self.fee_bps * factor, slippage_bps=self.slippage_bps * factor)


@dataclass(frozen=True)
class Exits:
    """Exit rules, as fractions of the entry price."""
    stop_pct: float
    target_pct: float = float("inf")
    trail_pct: float = 0.0              # Distance behind the best close; 0 disables
    trail_after_pct: float = 0.0        # Gain needed before the trail starts
    breakeven_after_pct: float = 0.0    # Gain needed to move to break-even; 0 disables
    breakeven_buffer_pct: float = 0.0
    max_hold_ms: Optional[int] = None
    on_reverse_signal: bool = True


@dataclass(frozen=True)
class Order:
    coin: str
    side: int                # +1 long, -1 short
    time: int                # When the signal was known: its bar's close, ms UTC
    fraction: float          # Notional as a share of account equity, leverage included
    exits: Exits
    leverage: float = 1.0    # Only decides where the position would be liquidated
    priority: float = 0.0    # Higher fills first when several signals arrive together
    tag: str = ""


@dataclass(frozen=True)
class Limits:
    max_positions: int = 10
    max_exposure: float = 1.5           # Total notional / equity
    cooldown_ms: int = 0                # Ignore signals this soon after an exit in the same coin
    max_delay_ms: int = HOUR_MS         # Drop a signal if no bar follows it this soon


@dataclass
class Result:
    capital: float
    trades: List[Dict]
    curve_time: np.ndarray
    curve: np.ndarray
    rejected: Dict[str, int] = field(default_factory=dict)
    funding_assumed: bool = False

    @property
    def final(self) -> float:
        return self.capital + sum(t["net"] for t in self.trades)


class Market:
    """Execution bars for one coin, with optional funding settlements."""

    def __init__(self, time, open, high, low, close, *, funding: Optional[Tuple[Sequence, Sequence]] = None):
        self.time = np.asarray(time, dtype=np.int64)
        self.open, self.high, self.low, self.close = (
            np.asarray(x, dtype=np.float64) for x in (open, high, low, close)
        )
        prices = np.stack([self.open, self.high, self.low, self.close]) if len(self.time) else np.ones((4, 0))
        if prices.shape[1] != len(self.time):
            raise ValueError("price arrays and times differ in length")
        if len(self.time) and np.any(np.diff(self.time) <= 0):
            raise ValueError("bar times must be strictly increasing")
        if not np.all(np.isfinite(prices)) or np.any(prices <= 0):
            raise ValueError("prices must be positive and finite")
        if np.any(self.high < np.maximum(self.open, self.close)) or np.any(self.low > np.minimum(self.open, self.close)):
            raise ValueError("a bar's high or low is inside its open/close")
        self.step = int(np.median(np.diff(self.time))) if len(self.time) > 1 else HOUR_MS
        # Repeated runs over the same signals ask the same questions; answer them once.
        self._walks: Dict[Tuple, Tuple] = {}
        self._bars: Dict[int, Tuple[int, Optional[int]]] = {}
        self._funding_time = None
        if funding is not None and len(funding[0]):
            when, rate = np.asarray(funding[0], dtype=np.int64), np.asarray(funding[1], dtype=np.float64)
            if len(when) != len(rate) or np.any(np.diff(when) <= 0) or not np.all(np.isfinite(rate)):
                raise ValueError("funding must be increasing times with finite rates")
            self._funding_time = when
            interval = int(np.median(np.diff(when))) if len(when) > 1 else 8 * HOUR_MS
            self._funding_known = (int(when[0]) - interval, int(when[-1]) + interval)
            at = np.minimum(np.searchsorted(self.time, when), len(self.time) - 1)
            # Funding is paid on the position's value at settlement, not at entry.
            self._funding_sum = np.r_[0.0, np.cumsum(rate * self.open[at])]

    def bar_at_or_after(self, when: int) -> int:
        return int(np.searchsorted(self.time, when))

    def fill_bar(self, when: int) -> Tuple[int, Optional[int]]:
        """(index, open time) of the bar an order known at ``when`` fills on; time is None past the end."""
        if when not in self._bars:
            index = self.bar_at_or_after(when)
            self._bars[when] = (index, int(self.time[index]) if index < len(self.time) else None)
        return self._bars[when]

    def funding(self, side: int, quantity: float, start: int, end: int, price: float,
                costs: Costs) -> Tuple[float, bool]:
        """(cost to the position, whether any of it was assumed) for settlements in (start, end]."""
        paid, unknown_ms = 0.0, end - start
        if self._funding_time is not None:
            a, b = np.searchsorted(self._funding_time, [start, end], side="right")
            paid = side * quantity * float(self._funding_sum[b] - self._funding_sum[a])
            known_from, known_to = self._funding_known
            unknown_ms = (end - start) - max(0, min(end, known_to) - max(start, known_from))
        if unknown_ms > 0:
            paid += quantity * price * costs.assumed_funding_bps_8h / 1e4 * unknown_ms / (8 * HOUR_MS)
        return paid, unknown_ms > 0

    def exit_from(self, index: int, side: int, entry: float, exits: Exits, leverage: float,
                  stop_index: int) -> Tuple[int, float, str, bool]:
        """First natural exit as (bar, raw price, reason, stop and target both touched)."""
        key = (index, side, entry, exits, leverage, stop_index)
        if key not in self._walks:
            self._walks[key] = self._walk(*key)
        return self._walks[key]

    def _walk(self, index, side, entry, exits, leverage, stop_index):
        # Work in "side space" (price * side), where up is good for both longs and shorts.
        base = side * entry
        # An isolated position is liquidated shortly before its margin is gone.
        liquidation_pct = 0.95 / max(leverage, 1.0)
        initial = base - min(exits.stop_pct, liquidation_pct) * entry
        hard_reason = "stop_loss" if exits.stop_pct <= liquidation_pct else "liquidation"
        target = base + exits.target_pct * entry
        end = stop_index
        if exits.max_hold_ms is not None:
            end = min(end, max(index + 1, self.bar_at_or_after(int(self.time[index]) + exits.max_hold_ms)))
        level = initial
        for a in range(index, end, _CHUNK):
            b = min(a + _CHUNK, end)
            opens, closes = side * self.open[a:b], side * self.close[a:b]
            worst = side * (self.low if side > 0 else self.high)[a:b]
            best = side * (self.high if side > 0 else self.low)[a:b]
            gain = (closes - base) / entry
            candidate = np.full(b - a, -np.inf)
            if exits.breakeven_after_pct > 0:
                candidate = np.where(gain >= exits.breakeven_after_pct, base + exits.breakeven_buffer_pct * entry, candidate)
            if exits.trail_pct > 0:
                trailed = closes - exits.trail_pct * np.abs(closes)
                candidate = np.maximum(candidate, np.where(gain >= exits.trail_after_pct, trailed, -np.inf))
            running = np.maximum(level, np.maximum.accumulate(candidate))
            stops = np.r_[level, running[:-1]]
            stopped, reached = worst <= stops, best >= target
            hit = stopped | reached
            if hit.any():
                k = int(np.argmax(hit))
                if stopped[k]:
                    reason = hard_reason if stops[k] == initial else "trailing_stop"
                    return a + k, float(side * min(stops[k], opens[k])), reason, bool(reached[k])
                return a + k, float(side * target), "take_profit", False
            level = float(running[-1])
        if end < stop_index:
            return end, float(self.open[end]), "time_limit", False
        return stop_index - 1, float(self.close[stop_index - 1]), "end_of_data", False


def _close(position: Dict, market: Market, index: int, price: float, reason: str, ambiguous: bool,
           costs: Costs) -> Dict:
    """Price an exit and return the finished trade."""
    side, quantity = position["side"], position["quantity"]
    fee, slip = costs.fee_bps / 1e4, costs.slippage_bps / 1e4
    fill = price * (1 - side * slip)
    fees = position["notional"] * fee + quantity * fill * fee
    exit_time = int(market.time[index])
    funding, assumed = market.funding(side, quantity, position["entry_time"], exit_time, position["entry_price"], costs)
    gross = side * quantity * (price - position["raw_entry"])
    slippage = side * quantity * ((position["entry_price"] - position["raw_entry"]) + (price - fill))
    return {
        "coin": position["coin"], "side": "long" if side > 0 else "short", "tag": position["tag"],
        "entry_time": position["entry_time"], "exit_time": exit_time,
        "entry_index": position["index"], "exit_index": index,
        "entry_price": position["entry_price"], "exit_price": fill, "exit_trigger": price,
        "quantity": quantity, "notional": position["notional"],
        "gross": gross, "fees": fees, "slippage": slippage, "funding": funding,
        "net": gross - fees - slippage - funding,
        "reason": reason, "ambiguous": ambiguous, "funding_assumed": assumed,
    }


def _done_time(trade: Dict, market: Market) -> int:
    """When an exit is certain to have happened: its bar's open, or its close if it was intrabar."""
    return trade["exit_time"] + (0 if trade["reason"] in _AT_OPEN else market.step)


def simulate(markets: Mapping[str, Market], orders: Sequence[Order], *, capital: float = 2_000.0,
             costs: Costs = Costs(), limits: Limits = Limits(), start: Optional[int] = None,
             end: Optional[int] = None, curve_time: Optional[Sequence[int]] = None) -> Result:
    """Run every order through one shared account.

    ``start``/``end`` restrict the window; positions still open at ``end`` are closed
    there and pay their exit costs.  Equity is marked hourly unless ``curve_time`` is given;
    pass an empty one to skip it.
    """
    if capital <= 0:
        raise ValueError("capital must be positive")
    firsts = [int(m.time[0]) for m in markets.values() if len(m.time)]
    lasts = [int(m.time[-1]) + m.step for m in markets.values() if len(m.time)]
    if not firsts:
        return Result(capital, [], np.zeros(0, np.int64), np.zeros(0))
    start = min(firsts) if start is None else start
    end = max(lasts) if end is None else end
    last_bar = {coin: m.bar_at_or_after(end) for coin, m in markets.items()}

    cash, trades, rejected = float(capital), [], Counter()
    held: Dict[str, Dict] = {}
    left_at: Dict[str, int] = {}

    def settle(now: Optional[int]) -> None:
        nonlocal cash
        done = [
            p for p in held.values()
            if now is None or p["exit_time"] < now or (p["exit_time"] == now and p["exit"][2] in _AT_OPEN)
        ]
        for p in sorted(done, key=lambda p: (p["exit_time"], p["coin"])):
            finish(p)

    def finish(position: Dict) -> None:
        nonlocal cash
        trade = _close(position, markets[position["coin"]], *position["exit"], costs)
        cash += trade["net"]
        trades.append(trade)
        left_at[position["coin"]] = _done_time(trade, markets[position["coin"]])
        del held[position["coin"]]

    for order in sorted(orders, key=lambda o: (o.time, -o.priority, o.coin)):
        if not start <= order.time < end:
            continue
        if order.side not in (1, -1) or not order.fraction > 0 or not order.exits.stop_pct > 0:
            raise ValueError(f"invalid order: {order}")
        market = markets[order.coin]
        index, now = market.fill_bar(order.time)
        if index >= last_bar[order.coin] or now - order.time > limits.max_delay_ms:
            rejected["no_price"] += 1
            continue
        current = held.get(order.coin)
        if current and now < current["exit_time"] and (
            order.side == current["side"] or not current["exits"].on_reverse_signal
        ):
            rejected["already_open"] += 1   # Nothing to do, so skip the bookkeeping below.
            continue
        settle(now)

        current = held.get(order.coin)
        if current:
            if order.side != current["side"] and current["exits"].on_reverse_signal:
                current["exit"] = (index, float(market.open[index]), "signal_reverse", False)
                finish(current)
            else:
                rejected["already_open"] += 1
            continue
        if order.coin in left_at and order.time - left_at[order.coin] < limits.cooldown_ms:
            rejected["cooldown"] += 1
            continue
        if cash <= 0:
            rejected["no_equity"] += 1
            continue
        if len(held) >= limits.max_positions:
            rejected["max_positions"] += 1
            continue
        notional = cash * order.fraction
        if sum(p["notional"] for p in held.values()) + notional > limits.max_exposure * cash * (1 + 1e-9):
            rejected["max_exposure"] += 1
            continue

        raw = float(market.open[index])
        entry = raw * (1 + order.side * costs.slippage_bps / 1e4)
        exit_ = market.exit_from(index, order.side, entry, order.exits, order.leverage, last_bar[order.coin])
        held[order.coin] = {
            "coin": order.coin, "side": order.side, "tag": order.tag, "exits": order.exits, "index": index,
            "entry_time": now, "raw_entry": raw, "entry_price": entry, "notional": notional,
            "quantity": notional / entry, "exit": exit_, "exit_time": int(market.time[exit_[0]]),
        }
    settle(None)
    trades.sort(key=lambda t: (t["exit_time"], t["coin"]))

    marks = np.arange(start + HOUR_MS, end + 1, HOUR_MS) if curve_time is None else np.asarray(curve_time, np.int64)
    return Result(capital, trades, marks, _equity(markets, trades, capital, marks), dict(rejected),
                  any(t["funding_assumed"] for t in trades))


def _equity(markets: Mapping[str, Market], trades: Sequence[Dict], capital: float, marks: np.ndarray) -> np.ndarray:
    """Account value at each mark: closed trades at their net, open ones at the last close."""
    if not len(marks):
        return np.zeros(0)
    step = np.zeros(len(marks) + 1)
    open_value = np.zeros(len(marks))
    for t in trades:
        market = markets[t["coin"]]
        done = int(np.searchsorted(marks, _done_time(t, market)))
        step[min(done, len(marks))] += t["net"]
        opened = int(np.searchsorted(marks, t["entry_time"], side="right"))
        if opened < done:
            last_close = np.searchsorted(market.time, marks[opened:done] - market.step, side="right") - 1
            side = 1 if t["side"] == "long" else -1
            value = side * t["quantity"] * (market.close[np.maximum(last_close, t["entry_index"])] - t["entry_price"])
            open_value[opened:done] += value - t["fees"] / 2
    curve = capital + np.cumsum(step[:-1]) + open_value
    curve[-1] = capital + sum(t["net"] for t in trades)
    return curve


def summarize(result: Result) -> Dict:
    """Headline numbers, with per-trade results in basis points of notional."""
    trades, curve = result.trades, np.r_[result.capital, result.curve]
    peak = np.maximum.accumulate(curve)
    out = {
        "final": round(result.final, 2),
        "return_pct": round((result.final / result.capital - 1) * 100, 2),
        "max_drawdown_pct": round(float(np.max((peak - curve) / peak)) * 100, 2),
        "trades": len(trades), "funding_assumed": result.funding_assumed, "rejected": result.rejected,
    }
    if trades:
        total = {k: sum(t[k] for t in trades) for k in ("gross", "fees", "slippage", "funding", "net", "notional")}
        out.update(
            win_rate=round(sum(t["net"] > 0 for t in trades) / len(trades), 4),
            gross=round(total["gross"], 2), fees=round(total["fees"], 2),
            slippage=round(total["slippage"], 2), funding=round(total["funding"], 2),
            gross_bps=round(total["gross"] / total["notional"] * 1e4, 2),
            net_bps=round(total["net"] / total["notional"] * 1e4, 2),
            average_hold_hours=round(sum(t["exit_time"] - t["entry_time"] for t in trades) / len(trades) / HOUR_MS, 1),
        )
    return out
