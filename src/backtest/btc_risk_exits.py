"""Offline sizing and causal exits for the frozen weekly BTC direction cohort."""
from math import fsum, isfinite, sqrt
from typing import NamedTuple

from src.backtest.direction_pair import direction
from src.backtest.lower_turnover import CAPITAL, DAY, SLIPPAGE_BPS, STEP, Position, price_leg, utc
from src.backtest.pressure_shadow import account

WEEKLY_TARGET = .0125
FIXED = .25
# (sizing, daily trend failure, trailing exit). No search or winner selection.
ARMS = {
    "direction": ("full", False, False),
    "quarter": ("quarter", False, False),
    "dynamic": ("dynamic", False, False),
    "trend": ("full", True, False),
    "trail": ("full", False, True),
    "exits": ("full", True, True),
    "dynamic_trend": ("dynamic", True, False),
    "dynamic_trail": ("dynamic", False, True),
    "combined": ("dynamic", True, True),
}


class Plan(NamedTuple):
    position: Position
    fraction: float
    reason: str
    trigger: dict | None


def plan(p, tape, arm):
    sizing, check_trend, trail = ARMS[arm]
    vols = p.features["vol_7d"], p.features["vol_30d"]
    if (set(p.weights) != {"BTC"} or abs(p.weights["BTC"]) != 1
            or not p.decision < p.entry < p.exit or any(t % STEP for t in p[:3])
            or not all(isfinite(v) and v >= 0 for v in vols) or not max(vols)):
        raise ValueError("invalid BTC risk inputs")
    sigma = max(vols)
    fraction = {"full": 1., "quarter": FIXED, "dynamic": min(1., WEEKLY_TARGET / (sqrt(7) * sigma))}[sizing]
    if check_trend or trail:
        side = p.weights["BTC"]
        anchor = tape[p.entry].open
        distance = anchor * sigma
        best = 0.
        # A bar closing at t can trigger a market order for t + STEP, never at its own close.
        for t in range(p.entry + STEP, p.exit - STEP, STEP):
            bar = tape[t - STEP]
            if check_trend and t % DAY == 0:
                fast = direction(tape, t)["fast"]
                if side * (bar.close - fast) <= 0:
                    return Plan(p._replace(exit=t + STEP), fraction, "trend",
                                {"at": utc(t), "close": bar.close, "fast": fast})
            if trail:
                # Only earlier completed bars can arm or move the line being tested.
                if best >= distance and side * (bar.close - anchor) <= best - distance:
                    return Plan(p._replace(exit=t + STEP), fraction, "trail",
                                {"at": utc(t), "close": bar.close, "line": anchor + side * (best - distance)})
                extreme = bar.high if side > 0 else bar.low
                best = max(best, side * (extreme - anchor))
    return Plan(p, fraction, "weekly", None)


def price(plans, tape, rates, mode, *, mark=True):
    equity = peak = CAPITAL
    bound = 0.
    ledger = []
    for p, fraction, reason, trigger in plans:
        if not 0 < fraction <= 1 or not equity > 0:
            raise ValueError("invalid exposure or depleted account")
        leg, (_, slope, constant, charges) = price_leg(
            tape, rates, p, "BTC", p.weights["BTC"], equity * fraction, mode)
        # Only the allocated budget buys exposure. Idle cash stays in portfolio equity.
        if mark:
            cash = equity + constant
            for u in range(p.entry, p.exit, STEP):
                bar = tape[u]
                cash -= charges.get(u, 0.)
                high, low = (bar.high, bar.low) if slope > 0 else (bar.low, bar.high)
                peak = max(peak, cash + slope * high)
                bound = max(bound, 100 * (1 - (cash + slope * low) / peak))
        totals = {key: leg[key] for key in ("gross", "net", "fees", "spread", "slippage", "funding")}
        ledger.append((p.decision, {"state": "priced", "entry": utc(p.entry), "exit": utc(p.exit),
                                    "features": p.features, "legs": [leg], "fraction": fraction,
                                    "reason": reason, "trigger": trigger, **totals}))
        equity += leg["net"]
        peak = max(peak, equity)
        bound = max(bound, 100 * (1 - equity / peak))
    stats = account(ledger)
    stats["drawdown_bound_pct"] = bound if mark else None
    for key in ("gross", "spread", "funding"):
        stats[key] = fsum(row[key] for _, row in ledger)
    return stats


def replay(positions, tape, rates, overhead, arm):
    if any(a.exit >= b.decision for a, b in zip(positions, positions[1:])):
        raise ValueError("overlapping original BTC slots")
    plans = [plan(p, tape, arm) for p in positions]
    results = {mode: price(plans, tape, rates, mode) for mode in SLIPPAGE_BPS}
    for stats in results.values():
        stats["after_overhead"] = stats["measured_balance"] - overhead
    stress = results["stress"]
    best = sorted(stress["fills"], key=lambda x: -x["net"])[:5]
    omit = {row["signal"] for row in best if row["net"] > 0}
    rest = [item for item in plans if utc(item.position.decision) not in omit]
    stress["net_without_best_five"] = price(rest, tape, rates, "stress", mark=False)["net"]
    return results
