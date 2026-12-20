"""Fixed exit challengers for independent single-asset accounts. No order interface."""
from math import floor, fsum, isfinite
from typing import NamedTuple

from src.backtest.btc_risk_exits import Plan
from src.backtest.direction_pair import direction
from src.backtest.entry_validation import SETTLEMENT
from src.backtest.lower_turnover import (
    CAPITAL, DAY, FEE_BPS, SLIPPAGE_BPS, STEP, daily, trend, utc,
)
from src.backtest.pressure_shadow import account

# Assumed dollar half spreads and quantity scales. These are simulations, not order constraints.
COSTS = {"BTC": (.50, 100000), "ETH": (.05, 10000), "SOL": (.005, 100)}
WEEK = 7 * DAY
BLOCK = DAY // 6
# (trail type, early protection, allocation)
ARMS = {"direction": ("none", False, 1.), "trail": ("fixed", False, 1.),
        "half_trail": ("fixed", False, .5), "early": ("none", True, 1.),
        "protected": ("fixed", True, 1.), "adaptive": ("adaptive", False, 1.),
        "both": ("adaptive", True, 1.), "half_both": ("adaptive", True, .5)}


def signal(tape, t, symbol):
    p = trend(t, daily(tape, t))
    if p is None:
        return None
    side = p.weights["BTC"]
    values = direction(tape, t)
    if side != values["direction"]:
        return None
    return p._replace(weights={symbol: side}, features={**p.features, **values})


def width(tape, t, side):
    # Six completed 4-hour price changes. Opposing or flat moves give the narrowest trail.
    levels = [tape[t - STEP - i * BLOCK].close for i in range(6, -1, -1)]
    distance = fsum(abs(a - b) for a, b in zip(levels, levels[1:]))
    efficiency = side * (levels[-1] - levels[0]) / distance if distance else 0.
    return .75 + .75 * max(0., min(1., efficiency))


class Trail(NamedTuple):
    best: float = 0.
    line: float | None = None


def advance(state, bar, side, anchor, unit, multiple, early):
    """Test the previous line first. A new extreme cannot trigger its own bar."""
    line = state.line
    if line is not None and side * (bar.close - anchor) <= line:
        return state, "trail"
    if early and line is None and side * (bar.close - anchor) <= -unit:
        return state, "early"
    extreme = bar.high if side > 0 else bar.low
    best = max(state.best, side * (extreme - anchor))
    if multiple is not None and best >= unit:
        line = max(0. if line is None else line, best - multiple * unit)
    return Trail(best, line), None


def scale(p, anchor):
    vols = p.features["vol_7d"], p.features["vol_30d"]
    if not all(isfinite(v) and v >= 0 for v in vols) or max(vols) <= 0 or not anchor > 0:
        raise ValueError("invalid risk scale")
    return max(vols) * anchor


def schedule_exit(p, tape, arm):
    style, early, fraction = ARMS[arm]
    side, = p.weights.values()
    if abs(side) != 1 or not p.decision < p.entry < p.exit:
        raise ValueError("invalid direction position")
    if style != "none" or early:
        anchor = tape[p.entry].open
        unit = scale(p, anchor)
        state = Trail()
        multiple = None if style == "none" else 1.
        for u in range(p.entry, p.exit - 2 * STEP, STEP):
            if style == "adaptive" and (u == p.entry or u % BLOCK == 0):
                multiple = width(tape, u // BLOCK * BLOCK, side)
            state, reason = advance(state, tape[u], side, anchor, unit, multiple, early)
            if reason:
                level = -unit if reason == "early" else state.line
                return Plan(p._replace(exit=u + 2 * STEP), fraction, reason,
                            {"at": utc(u + STEP), "close": tape[u].close, "line": anchor + side * level})
    return Plan(p, fraction, "weekly", None)


def settlements(symbol, start, end):
    # SOL temporarily settled at 4h and 2h intervals in November 2022.
    hour = DAY // 24
    for u in range((start // hour + 1) * hour, end + 1, hour):
        interval = SETTLEMENT
        if symbol == "SOL" and 1668009600000 < u <= 1668758400000:
            interval = (4 if u <= 1668052800000 else 2) * hour
        if u % interval == 0:
            yield u


def account_path(plans, tape, rates, symbol, mode, overhead, *, mark=True):
    half, precision = COSTS[symbol]
    fee, slip = FEE_BPS / 1e4, SLIPPAGE_BPS[mode] / 1e4
    equity = peak = CAPITAL
    bound, last = 0., -1
    ledger = []
    for p, fraction, reason, trigger in plans:
        side = p.weights[symbol]
        if (not last < p.decision < p.entry < p.exit or abs(side) != 1 or len(p.weights) != 1
                or not 0 < fraction <= 1 or not equity > 0):
            raise ValueError("invalid trade")
        last = p.exit
        a, b = tape[p.entry].open, tape[p.exit].open
        entry, exit_px = (a + side * half) * (1 + side * slip), (b - side * half) * (1 - side * slip)
        qty = floor(equity * fraction / (entry * (1 + fee)) * precision) / precision
        if not qty:
            raise ValueError("empty quantity")
        charges = {u: side * qty * tape[u].open * rates[u] for u in settlements(symbol, p.entry, p.exit)}
        fees, funding = qty * fee * (entry + exit_px), fsum(charges.values())
        net = side * qty * (exit_px - entry) - fees - funding
        if mark:
            slope = qty * (side - fee) * (1 - side * slip)
            constant = -qty * entry * (side + fee) - slope * side * half
            cash = equity + constant
            for u in range(p.entry, p.exit, STEP):
                cash -= charges.get(u, 0.)
                bar = tape[u]
                best, worst = (bar.high, bar.low) if side > 0 else (bar.low, bar.high)
                peak = max(peak, cash + slope * best)
                bound = max(bound, 100 * (1 - (cash + slope * worst) / peak))
        equity += net
        peak = max(peak, equity)
        bound = max(bound, 100 * (1 - equity / peak))
        totals = {"gross": side * qty * (b - a), "fees": fees, "slippage": qty * (a + b) * slip,
                  "spread": 2 * half * qty, "funding": funding, "net": net}
        leg = {"symbol": symbol, "side": int(side), "quantity": qty, "entry": entry, "exit": exit_px, **totals}
        ledger.append((p.decision, {"state": "priced", "entry": utc(p.entry), "exit": utc(p.exit),
                                    "features": p.features, "legs": [leg], "fraction": fraction,
                                    "reason": reason, "trigger": trigger, **totals}))
    stats = account(ledger)
    stats.update(drawdown_bound_pct=bound if mark else None, after_overhead=equity - overhead)
    for key in ("gross", "spread", "funding"):
        stats[key] = fsum(row[key] for _, row in ledger)
    return stats


def compare(plans, tape, rates, symbol, overhead):
    results = {m: account_path(plans, tape, rates, symbol, m, overhead) for m in SLIPPAGE_BPS}
    stress = results["stress"]
    best = sorted(stress["fills"], key=lambda x: -x["net"])[:5]
    omit = {row["signal"] for row in best if row["net"] > 0}
    rest = [item for item in plans if utc(item.position.decision) not in omit]
    stress["net_without_best_five"] = account_path(rest, tape, rates, symbol, "stress", overhead, mark=False)["net"]
    return results
