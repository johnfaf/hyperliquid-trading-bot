"""Frozen weekly hypotheses, on one unlevered book. No network or order interface."""
from math import floor, fsum, isclose
import numpy as np

from src.backtest.exit_protection import COSTS, DAY, SLIPPAGE_BPS, STEP, WEEK, settlements, signal
from src.backtest.lower_turnover import utc
from src.backtest.portfolio_paths import MarketWeek, annual, evaluate
from src.backtest.portfolio_selection import Order
from src.backtest.shared_portfolio import (
    CAPITAL, EQUAL, FEE, MONTHLY, POLICIES, SELECTED, SYMBOLS, bills, charge, new_book,
)

BASKET = ("ADA", "BNB", "DOGE", "LINK", "LTC", "XRP")
TILT = {"BTC": .2, "ETH": .6, "SOL": .2}
SPOT_FEE = .0007
ARMS = ("selected", "quarter", "eth", "carry", "breadth", "brake", "combined")
PRIMARY = "combined"


def throttle(previous, loss):
    """Cut at 3%, 5%, 7%; recover one tier per Monday with a one-point buffer."""
    tier = sum(loss >= x for x in (.03, .05, .07))
    if tier < previous:
        tier = previous - int(loss < (.02, .04, .06)[previous - 1])
    return tier, (1., .5, .25, .1)[tier]


def features(w, futures, rates, spot):
    votes = []
    for s in BASKET:
        a, b, c = (spot[s][w - i * DAY].close for i in (31, 8, 1))
        votes.append(int(c > max(a, b)) - int(c < min(a, b)))
    breadth = int(votes.count(1) >= 4) - int(votes.count(-1) >= 4)
    sides, moves, carry = {}, {}, {}
    for s in SYMBOLS:
        p = signal(futures[s], w, s)
        if p:
            sides[s] = int(p.weights[s])
        mid = futures[s][w - STEP].close
        moves[s] = mid / futures[s][w - STEP - WEEK].close - 1
        basis = mid / spot[s][w - STEP].close - 1
        # Exclude the settlement at the decision, which can be posted late.
        paid = fsum(rates[s][u] for u in settlements(s, w - WEEK - 1, w - 1))
        carry[s] = {"basis": basis, "funding": paid,
                    "eligible": paid > 0 and basis >= 0 and basis + paid >= .0042}
    lead = sides.get("ETH", 0) * (moves["ETH"] - (moves["BTC"] + moves["SOL"]) / 2) > 0
    return {"breadth": breadth, "votes": votes, "sides": sides, "eth_leads": lead, "carry": carry}


def orders(state, arm, factor):
    if arm not in ARMS or not 0 < factor <= 1:
        raise ValueError("invalid allocation")
    weights = EQUAL
    if arm == "quarter":
        weights = POLICIES["quarter"][1]
    if arm in ("eth", PRIMARY) and state["eth_leads"]:
        weights = TILT
    result = []
    for s in SYMBOLS:
        side = state["sides"].get(s)
        weight = weights[s] * factor
        if arm != "carry" and side and (arm not in ("breadth", PRIMARY) or state["breadth"] == side):
            result.append(Order(s, side, weight, SELECTED[s], 7))
        elif arm in ("carry", PRIMARY) and state["carry"][s]["eligible"]:
            result.append(Order(s, -1, weight, "basis", 7))
    return result


class HedgedWeek(MarketWeek):
    """One basis slot reserves cash for spot AND the same quantity short perp."""

    def __init__(self, w, prices, rates, spot):
        super().__init__(w, prices, rates)
        self.spot = spot
        self.spot_marks = {}

    def leg(self, order, mode, cash):
        if order.rule != "basis":
            return super().leg(order, mode, cash)
        if order.side != -1 or order.days != 7:
            raise ValueError("invalid hedge")
        s, t, u = order.asset, self.w + STEP, self.w + WEEK - STEP
        tape = self.spot[s]
        half, scale = COSTS[s]
        slip = SLIPPAGE_BPS[mode] / 10000
        buy = (tape[t].open + half) * (1 + slip)
        short = (self.prices[s][t].open - half) * (1 - slip)
        unit = buy * (1 + SPOT_FEE) + short * (1 + FEE)
        qty = floor(cash * order.weight / unit * scale) / scale
        if qty <= 0:
            raise ValueError("insufficient paired budget")
        perp = order._replace(rule="direction", weight=(qty + .25 / scale) * short * (1 + FEE) / cash)
        used, trade, up, down = super().leg(perp, mode, cash)
        if trade["quantity"] != qty:
            raise ValueError("hedge quantity mismatch")
        if s not in self.spot_marks:
            bars = [tape[k] for k in range(t, u, STEP)]
            self.spot_marks[s] = (np.array([b.high for b in bars]), np.array([b.low for b in bars]))

        def gain(px):
            return qty * ((px - half) * (1 - slip) * (1 - SPOT_FEE) - buy * (1 + SPOT_FEE))

        sell = (tape[u].open - half) * (1 - slip)
        net = gain(tape[u].open)
        trade.update(reason="basis", weight=order.weight, spot_entry=buy, spot_exit=sell,
                     spot_net=net, perp_net=trade["net"], net=trade["net"] + net,
                     fees=trade["fees"] + qty * SPOT_FEE * (buy + sell),
                     gross=trade["gross"] + qty * (tape[u].open - tape[t].open),
                     spread=trade["spread"] + qty * 2 * half,
                     slippage=trade["slippage"] + qty * slip * (tape[t].open + tape[u].open))
        high, low = self.spot_marks[s]
        return used + qty * buy * (1 + SPOT_FEE), trade, up + gain(high), down + gain(low)


def schedule(start, end, futures, rates, spot):
    # 1970-01-05 was a Monday.
    monday = start + (4 * DAY - start) % WEEK
    for w in range(monday, end - WEEK + 1, WEEK):
        market = HedgedWeek(w, futures, rates, spot)
        yield market, features(w, futures, rates, spot)


def simulate(cohorts, arm, mode, start, end, months=None):
    # The two-week extension starts Nov 30. November was billed in the parent.
    dates = bills(start, months) if months else [start + DAY]
    book = new_book(arm, mode, dates)
    weeks, fills, tier = [], [], 0
    for market, state in cohorts:
        w = market.w
        charge(book, w)
        cash = book["cash"]
        loss = 1 - cash / book["peak"]
        factor = 1.
        if arm in ("brake", PRIMARY):
            tier, factor = throttle(tier, loss)
        positions = orders(state, arm, factor)
        due = book["bills"]
        # Charge a remaining weekly bill on its exact calendar boundary.
        invoice = due[0] if due and due[0] < w + WEEK else None
        trades, high, low = evaluate(market, positions, cash, mode, invoice)
        if invoice:
            due.pop(0)
            book["paid"] += MONTHLY
        for trade in trades:
            if not isclose(trade["gross"] - trade["fees"] - trade["spread"] - trade["slippage"]
                           - trade["funding"], trade["net"], abs_tol=1e-7):
                raise ValueError("cost attribution drift")
        peak = np.maximum.accumulate(np.maximum(book["peak"], cash + high))
        dd = 1 - (cash + low) / peak
        book["dd"] = max(book["dd"], float(dd.max()))
        book["peak"] = float(peak[-1])
        book["cash"] = cash + float(low[-1])
        if cash + float(low.min()) <= 0:
            raise ValueError("account depleted")
        fills.extend(trades)
        weeks.append({"week": utc(w), "factor": factor, "balance": book["cash"],
                      "gross_weight": fsum(o.weight for o in positions), "dd_pct": 100 * book["dd"]})
    charge(book, end - 1)
    if book["bills"] or not isclose(CAPITAL + fsum(t["net"] for t in fills) - book["paid"],
                                   book["cash"], abs_tol=1e-7):
        raise ValueError("shared ledger drift")
    return {"balance": book["cash"], "dd_pct": 100 * book["dd"], "hosting": book["paid"],
            "return_pct": 100 * (book["cash"] / CAPITAL - 1),
            "cagr": annual(book["cash"], months) if months else None,
            "weeks": weeks, "fills": fills, "trades": len(fills)}
