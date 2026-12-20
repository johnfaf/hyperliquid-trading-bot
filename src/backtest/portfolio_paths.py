"""Joint weekly account paths and a paired block bootstrap, including intrabar risk."""
from math import fsum, isclose

import numpy as np

from src.backtest.exit_protection import DAY, STEP, WEEK, schedule_exit, settlements, signal
from src.backtest.lower_turnover import Position, utc
from src.backtest.monte_carlo import MonteCarloConfig, MonteCarloSimulator
from src.backtest.shared_portfolio import (
    CAPITAL, MONTHLY, SLIPPAGE_BPS, bills, charge, close, enter, new_book,
)

PATHS = 10000
SEED = 20261220
SPAN = 4
IDLE = (1., 1., 1., 0., False)


class MarketWeek:
    """Quantities change with account cash. Unit price paths do not."""

    def __init__(self, w, prices, rates):
        self.w = w
        self.prices = prices
        self.rates = rates
        self.plans = {}
        self.marks = {}

    def leg(self, order, mode, cash):
        s, side, weight, rule, days = order
        key = (s, side, rule, days)
        tape = self.prices[s]
        if key not in self.plans:
            p = Position(self.w, self.w + STEP, self.w + days * DAY - STEP, {s: side}, {})
            if rule != "direction":
                p = signal(tape, self.w, s)
                if not p or p.weights[s] != side or days != 7:
                    raise ValueError("unmatched trend exit")
            self.plans[key] = schedule_exit(p, tape, rule)
        plan = self.plans[key]
        start, end = plan.position.entry, plan.position.exit
        impact = SLIPPAGE_BPS[mode] / 10000
        pos = {"side": side, "budget": cash * weight, "week": self.w, "weight": weight,
               "reason": plan.reason, "out": end}
        used = enter(pos, s, tape[start].open, impact)
        if not used:
            raise ValueError("insufficient allocation")
        if key not in self.marks:
            bars = [tape[u] for u in range(start, end, STEP)]
            highs = np.array([b.high for b in bars])
            lows = np.array([b.low for b in bars])
            carry = np.zeros(len(bars) + 1)
            for u in settlements(s, start, end):
                carry[(u - start) // STEP] = side * tape[u].open * self.rates[s][u]
            self.marks[key] = highs, lows, carry.cumsum()
        highs, lows, carry = self.marks[key]
        pos["carry"] = float(carry[-1]) * pos["qty"]
        trade = close(pos, s, end, tape[end].open, impact)
        offset = pos["constant"] - pos["qty"] * carry[:-1]
        best, worst = (highs, lows) if side > 0 else (lows, highs)
        return used, trade, pos["slope"] * best + offset, pos["slope"] * worst + offset


def evaluate(market, orders, cash, mode, bill_at=None):
    """Return dollars relative to pre-entry cash. A settled leg stays in cash until week end."""
    if len({o.asset for o in orders}) != len(orders) or any(
            not 0 < o.weight <= 1 or abs(o.side) != 1 or not 1 <= o.days <= 7 for o in orders):
        raise ValueError("invalid or duplicate leg")
    if fsum(o.weight for o in orders) > 1:
        raise ValueError("excess exposure")
    legs = [market.leg(order, mode, cash) for order in orders]
    if fsum(leg[0] for leg in legs) > cash + 1e-7:
        raise ValueError("overbooked account")
    n = max((len(leg[2]) for leg in legs), default=0) + 1
    high, low = np.zeros(n), np.zeros(n)
    fills = []
    for _, trade, up, down in legs:
        cut = len(up)
        high[:cut] += up
        low[:cut] += down
        high[cut:] += trade["net"]
        low[cut:] += trade["net"]
        fills.append(trade)
    if bill_at is not None:
        idx = min(n - 1, (bill_at - market.w - STEP) // STEP)
        if not market.w < bill_at < market.w + WEEK or idx < 0:
            raise ValueError("invalid billing date")
        high[idx:] -= MONTHLY
        low[idx:] -= MONTHLY
    return fills, high, low


def metrics(cash, high, low):
    """End, highest, lowest and worst internal loss capture a whole joint week."""
    if not cash > 0 or not np.all(np.isfinite(high)) or not np.all(np.isfinite(low)) or cash + low.min() <= 0:
        raise ValueError("invalid or depleted account")
    peak = np.maximum.accumulate(np.maximum(high, 0.))
    dd = 1 - (cash + low) / (cash + peak)
    return (1 + float(low[-1]) / cash, 1 + float(peak[-1]) / cash,
            1 + float(min(0., low.min())) / cash, float(dd.max()))


def replay(decisions, mode, start, end, months, billed, omit=()):
    book = new_book("research", mode, bills(start, months) if billed else [])
    weeks, trades = [], []
    for w, market, orders in decisions:
        charge(book, w)
        cash = book["cash"]
        if w in omit:
            orders = []
        due = book["bills"]
        bill_at = due[0] if due and due[0] < w + WEEK else None
        fills, high, low = evaluate(market, orders, cash, mode, bill_at)
        if bill_at is not None:
            due.pop(0)
            book["paid"] += MONTHLY
        peak = np.maximum.accumulate(np.maximum(book["peak"], cash + high))
        dd = 1 - (cash + low) / peak
        worst = int(dd.argmax())
        if dd[worst] > book["dd"]:
            book["dd"] = float(dd[worst])
            book["dd_at"] = w + (worst + 1) * STEP
            if bill_at and worst == len(low) - 1:
                book["dd_at"] = max(book["dd_at"], bill_at)
        book["peak"] = float(peak[-1])
        book["cash"] = cash + float(low[-1])
        net = fsum(row["net"] for row in fills)
        weeks.append({"week": utc(w), "balance": book["cash"], "dd_pct": 100 * book["dd"],
                      "net": net, "gross_weight": fsum(o.weight for o in orders),
                      "factors": metrics(cash, high, low)})
        trades.extend(fills)
    charge(book, end - 1)
    if book["bills"] or not isclose(CAPITAL + fsum(x["net"] for x in trades) - book["paid"],
                                   book["cash"], abs_tol=1e-7):
        raise ValueError("unreconciled shared ledger")
    return {"balance": book["cash"], "cagr": annual(book["cash"], months), "hosting": book["paid"],
            "dd_pct": 100 * book["dd"], "worst_at": utc(book["dd_at"]) if book["dd_at"] else None,
            "trades": len(trades), "wins": sum(row["net"] > 0 for row in trades),
            "weeks": weeks, "fills": trades}


def annual(balance, months):
    return 100 * ((balance / CAPITAL) ** (12 / months) - 1)


def sample_index(n, count=PATHS):
    """Circular four-week blocks. Use the same sampled histories for all policies."""
    if n < SPAN or count < 1:
        raise ValueError("insufficient history")
    rng = np.random.default_rng(SEED)
    config = MonteCarloConfig(bootstrap_method="block", block_size=SPAN)
    values = np.arange(n)
    return np.stack([MonteCarloSimulator._sample_returns(values, trades_per_path=n, cfg=config, rng=rng)
                     for _ in range(count)])


def stress_paths(factors, index, months):
    """Bootstrap joint trading factors, not account balances or independently shuffled legs."""
    factors = np.asarray(factors, dtype=float)
    paths, length = index.shape
    if factors.shape != (length, 4) or not 0 < months <= length or not np.isfinite(factors).all():
        raise ValueError("bad portfolio paths")
    equity = np.full(paths, float(CAPITAL))
    peak, dd = equity.copy(), np.zeros(paths)
    # Fixed bills cannot be resampled as proportional trading losses.
    billing = set(np.arange(months) * length // months)
    for k in range(length):
        if k in billing:
            equity -= MONTHLY
        end, hi, lo, inside = factors[index[:, k]].T
        dd = np.maximum(dd, np.maximum(inside, 1 - equity * lo / peak))
        peak = np.maximum(peak, equity * hi)
        equity *= end
        if np.any(equity <= 0):
            raise ValueError("depleted bootstrap path")
    growth = annual(equity, months)
    return {"paths": paths, "dd_breach_pct": float(100 * np.mean(dd >= .1)),
            "loss_pct": float(100 * np.mean(equity < CAPITAL)),
            "target_pct": float(100 * np.mean((growth >= 10) & (dd < .1))),
            "band_pct": float(100 * np.mean((growth >= 10) & (growth <= 15) & (dd < .1))),
            "dd_p95": float(100 * np.percentile(dd, 95)), "cagr_p05_p50_p95": np.percentile(growth, [5, 50, 95]).tolist()}
