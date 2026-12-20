"""Frozen directional overlays. Reuse the prior cash, funding and five-minute marking model."""
from itertools import combinations
from math import fsum, sqrt
from statistics import stdev

from src.backtest.btc_risk_exits import Plan
from src.backtest.direction_pair import direction
from src.backtest.exit_protection import STEP, WEEK, scale, schedule_exit, signal, utc
from src.backtest.lower_turnover import daily, returns
from src.backtest.portfolio_breadth import orders
from src.backtest.portfolio_recovery import RecoveryWeek, inputs
from src.backtest.portfolio_selection import corr
from src.backtest.shared_portfolio import SELECTED, SYMBOLS

PRIMARY = "stack"
CONTROL = "combined_off"
ARMS = (CONTROL, "regime", "eth", "correlation", "lock", PRIMARY)
TRAIN = 52


def classify(moves, directions):
    """Use two independent confirmations; a volatility shock takes precedence."""
    unstable = sum(stdev(r[-7:]) > 1.5 * stdev(r) or abs(r[-1]) > 2.5 * stdev(r)
                   for r in moves.values())
    if unstable >= 2:
        return "unstable"
    for side, name in ((1, "up"), (-1, "down")):
        if list(directions.values()).count(side) >= 2:
            return name
    return "range"


def observe(w, prices, rates, spot, *, hourly=False):
    state = inputs(w, prices, rates, spot, hourly=hourly)
    moves = {s: returns(daily(prices[s], w)) for s in SYMBOLS}
    directions = {s: direction(prices[s], w)["direction"] for s in SYMBOLS}
    side = state["sides"].get("ETH", 0)
    impulse = {s: fsum(r[-3:]) for s, r in moves.items()}
    relative = impulse["ETH"] - (impulse["BTC"] + impulse["SOL"]) / 2
    # Reward leadership only if the most recent three days still confirm it.
    eth = 1. if side * relative > 0 and side * impulse["ETH"] > 0 else .5
    if side * impulse["ETH"] < 0 and side * relative < 0:
        eth = .25
    pairs = {a + b: corr(moves[a], moves[b]) for a, b in combinations(SYMBOLS, 2)}
    return {**state, "regime": classify(moves, directions), "eth_factor": eth, "pairs": pairs}


def cluster(legs, state):
    """Don't credit negative correlations or lever up less correlated positions."""
    loads = {p.asset: p.weight * state["sigma"][p.asset] for p in legs if p.rule != "basis"}
    sides = {p.asset: p.side for p in legs}
    independent = fsum(x * x for x in loads.values())
    common = 0.
    for a, b in combinations(SYMBOLS, 2):
        if a in loads and b in loads:
            rho = state["pairs"][a + b] * sides[a] * sides[b]
            common += 2 * max(0., rho) * loads[a] * loads[b]
    return sqrt(independent / (independent + common)) if independent else 1.


def allocate(arm, state):
    if arm not in ARMS:
        raise ValueError("unregistered policy")
    legs = []
    for p in orders(state, "combined", 1.):
        if p.rule == "basis":
            legs.append(p)
            continue
        weight = p.weight
        if arm in ("regime", PRIMARY):
            regime = state["regime"]
            if regime == "unstable" or regime == ("down" if p.side > 0 else "up"):
                continue
            if regime == "range":
                weight *= .5
        if arm in ("eth", PRIMARY) and p.asset == "ETH":
            weight *= state["eth_factor"]
        rule = "lock" if arm in ("lock", PRIMARY) else p.rule
        legs.append(p._replace(weight=weight, rule=rule))
    if arm in ("correlation", PRIMARY):
        factor = cluster(legs, state)
        legs = [p if p.rule == "basis" else p._replace(weight=p.weight * factor) for p in legs]
    return legs


def profit_lock(position, tape, prior):
    """Arm after a daily sigma of profit. Keep half the best close, trailing by at most one sigma."""
    side, = position.weights.values()
    anchor = tape[position.entry].open
    unit = scale(position, anchor)
    line = None
    for t in range(position.entry, prior.position.exit - 2 * STEP, STEP):
        move = side * (tape[t].close - anchor)
        if line is not None and move <= line:
            return Plan(position._replace(exit=t + 2 * STEP), 1., "profit_lock",
                        {"at": utc(t + STEP), "close": tape[t].close, "line": anchor + side * line})
        if move >= unit:
            line = max(line or 0., .5 * move, move - unit)
    return prior


class RegimeWeek(RecoveryWeek):
    def leg(self, order, mode, cash):
        if order.rule == "lock":
            s = order.asset
            key = (s, order.side, order.rule, order.days)
            if key not in self.plans:
                tape = self.prices[s]
                p = signal(tape, self.w, s)
                if not p or p.weights[s] != order.side or order.days != 7:
                    raise ValueError("unmatched lock signal")
                self.plans[key] = profit_lock(p, tape, schedule_exit(p, tape, SELECTED[s]))
        used, trade, high, low = super().leg(order, mode, cash)
        if order.rule == "lock" and trade["reason"] == "profit_lock":
            trade["trigger"] = self.plans[key].trigger
        return used, trade, high, low


def choose(history, cutoff):
    """One trailing year, fixed score and stable tie order. Never use incomplete labels."""
    sample = history[-TRAIN:]
    if len(sample) != TRAIN or [t for t, _ in sample] != list(range(cutoff - TRAIN * WEEK, cutoff, WEEK)):
        raise ValueError("need exactly 52 prior completed weeks")
    scores = {}
    for arm in ARMS:
        value = peak = 1.
        dd = 0.
        for _, outcomes in sample:
            end, high, low, internal = outcomes[arm]
            dd = max(dd, internal, 1 - value * low / peak)
            peak = max(peak, value * high)
            value *= end
        scores[arm] = value - 1 - dd
    return {"cutoff": utc(cutoff), "first": utc(sample[0][0]), "scores": scores,
            "selected": max(scores, key=scores.get)}
