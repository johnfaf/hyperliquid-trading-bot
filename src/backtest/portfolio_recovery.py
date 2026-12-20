"""Shared recovery policies used unchanged by the replay and public forward study."""
from math import fsum, isclose

import numpy as np

from src.backtest.exit_protection import COSTS, DAY, STEP, WEEK, settlements, signal
from src.backtest.portfolio_breadth import HedgedWeek, SPOT_FEE, features, orders
from src.backtest.portfolio_intraday import DAILY_BUDGET, breadth_state
from src.backtest.portfolio_paths import annual, evaluate
from src.backtest.shared_portfolio import (
    CAPITAL, FEE, MONTHLY, SLIPPAGE_BPS, SYMBOLS, charge, new_book, utc,
)

HOUR = DAY // 24
RECOVERY = (.25, .5, .75, 1.)
ARMS = ("combined_off", "scaled", "rebuild", "volatility", "adaptive", "reserve", "equal_risk")
FORWARD = ("combined_off", "scaled", "adaptive", "reserve")
PRIMARY = "adaptive"
# Historical taker cost scenario, inclusive of builder charges, not a forecast.
EXPENSIVE = .001117


class RecoveryWeek(HedgedWeek):
    """Preserve prior marks and add hourly venue funding or extra per-side fees."""

    def __init__(self, w, prices, rates, spot, *, hourly=False, fee=FEE):
        super().__init__(w, prices, rates, spot)
        if not FEE <= fee <= .01:
            raise ValueError("invalid taker fee")
        self.extra = fee - FEE
        self.hourly = hourly
        self.deltas = {}

    def leg(self, order, mode, cash):
        s, side = order.asset, order.side
        half, _ = COSTS[s]
        impact = SLIPPAGE_BPS[mode] / 10000
        t = self.w + STEP
        tape = self.prices[s]
        entry = (tape[t].open + side * half) * (1 + side * impact)
        unit = entry * (1 + FEE)
        if order.rule == "basis":
            unit += (self.spot[s][t].open + half) * (1 + impact) * (1 + SPOT_FEE)
        reduced = order.weight * (unit / (unit + entry * self.extra))
        used, trade, up, down = super().leg(order._replace(weight=reduced), mode, cash)
        if not self.hourly and not self.extra:
            return used, trade, up, down
        qty, end = trade["quantity"], t + len(up) * STEP
        key = s, side, end, mode
        if key not in self.deltas:
            diff = np.zeros(len(up) + 1)
            if self.hourly:
                already = set(settlements(s, t, end))
                for u in range(self.w + HOUR, end + 1, HOUR):
                    if u not in already:
                        diff[(u - t) // STEP] = side * tape[u].open * self.rates[s][u]
            carry = diff.cumsum()
            highs, lows, _ = self.marks[(s, side, "direction" if order.rule == "basis" else order.rule, order.days)]

            def cost(px):
                return carry[:-1] + self.extra * (entry + (px - side * half) * (1 - side * impact))

            self.deltas[key] = cost(highs if side > 0 else lows), cost(lows if side > 0 else highs), carry[-1]
        upper, lower, carry = self.deltas[key]
        fees = self.extra * (entry + trade["exit"]) * qty
        funding = float(carry) * qty
        trade.update(weight=order.weight, fees=trade["fees"] + fees, funding=trade["funding"] + funding,
                     net=trade["net"] - fees - funding)
        if "perp_net" in trade:
            trade["perp_net"] -= fees + funding
        return used + qty * entry * self.extra, trade, up - qty * upper, down - qty * lower


def inputs(w, prices, rates, spot, *, hourly=False):
    state = features(w, prices, rates, spot)
    if hourly:
        for s in SYMBOLS:
            paid = fsum(rates[s][u] for u in range(w - WEEK, w, HOUR))
            basis = state["carry"][s]["basis"]
            state["carry"][s].update(funding=paid, eligible=paid > 0 and basis >= 0 and basis + paid >= .0042)
    state["persistent"] = breadth_state(spot, w)["persistent"]
    state["sigma"] = {}
    for s in state["sides"]:
        values = signal(prices[s], w, s).features
        state["sigma"][s] = max(values["vol_7d"], values["vol_30d"])
    return state


def new_account(arm, mode, dates):
    if arm not in ARMS:
        raise ValueError("unknown recovery strategy")
    return {**new_book(arm, mode, dates), "tier": 3, "active": 0, "recoveries": 0, "trades": 0}


def plan(book, w, state):
    charge(book, w)
    arm = book["policy"]
    if arm == "scaled":
        legs = orders({**state, "breadth": state["persistent"]}, "breadth", 1.)
    else:
        legs = orders(state, "combined", 1.)
    if arm == "equal_risk":
        # Do not reassign an inactive seat or lever an exceptionally quiet market.
        legs = [leg._replace(weight=min(leg.weight, .006 / max(.001, state["sigma"][leg.asset])))
                if leg.rule != "basis" else leg for leg in legs]
    risk = fsum(leg.weight * (state["sigma"][leg.asset] if leg.rule != "basis" else .005)
                for leg in legs)
    factor = RECOVERY[book["tier"]] if arm in ("rebuild", PRIMARY) else 1.
    if arm in ("scaled", "volatility", PRIMARY, "reserve") and risk:
        target = DAILY_BUDGET if arm == "scaled" else .02
        if arm == "reserve":
            # Spread remaining risk over a two-sigma week. Never reset the reported high.
            room = max(0., (book["cash"] - .90 * book["peak"] - 3 * MONTHLY) / book["cash"])
            target = min(target, room / (2 * 7 ** .5))
        factor *= min(1., target / risk)
    return [leg._replace(weight=leg.weight * factor) for leg in legs if
            leg.weight * factor * book["cash"] >= (25 if leg.rule == "basis" else 12)]


def recover(book, pnl, start):
    if book["policy"] not in ("rebuild", PRIMARY):
        return
    if pnl > 0 and book["tier"] < 3:
        book["tier"] += 1
        book["recoveries"] += 1
    elif pnl < 0:
        loss = 1 - book["cash"] / book["peak"]
        if loss >= .04 or pnl / start <= -.02:
            book["tier"] = max(0, book["tier"] - (2 if loss >= .07 else 1))


def settle(book, market, legs):
    w, cash = market.w, book["cash"]
    due = book["bills"]
    bill = due[0] if due and due[0] < w + WEEK else None
    trades, high, low = evaluate(market, legs, cash, book["mode"], bill)
    if bill is not None:
        due.pop(0)
        book["paid"] += MONTHLY
    peak = np.maximum.accumulate(np.maximum(book["peak"], cash + high))
    book["dd"] = max(book["dd"], float((1 - (cash + low) / peak).max()))
    book["cash"] = cash + float(low[-1])
    book["peak"] = float(peak[-1])
    net = fsum(t["net"] for t in trades)
    if cash + float(low.min()) <= 0 or not isclose(book["cash"], cash + net - (MONTHLY if bill else 0),
                                                 abs_tol=1e-7):
        raise ValueError("unreconciled or depleted portfolio")
    if trades:
        book["active"] += 1
        book["trades"] += len(trades)
        recover(book, net, cash)
    return trades


def play(cohort, arm, mode, dates, end, months):
    book = new_account(arm, mode, dates)
    fills, weeks = [], []
    for market, state in cohort:
        legs = plan(book, market.w, state)
        tier = book["tier"]
        fills.extend(settle(book, market, legs))
        weeks.append({"week": utc(market.w), "balance": book["cash"], "dd_pct": book["dd"] * 100,
                      "tier": tier, "gross_weight": fsum(x.weight for x in legs)})
    charge(book, end - 1)
    if book["bills"] or not isclose(CAPITAL + fsum(t["net"] for t in fills) - book["paid"], book["cash"],
                                   abs_tol=1e-7):
        raise ValueError("ledger drift")
    return {"balance": book["cash"], "hosting": book["paid"], "dd_pct": 100 * book["dd"],
            "return_pct": 100 * (book["cash"] / CAPITAL - 1), "recoveries": book["recoveries"],
            "cagr": annual(book["cash"], months) if months else None, "trades": len(fills),
            "weeks": weeks, "fills": fills}
