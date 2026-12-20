from math import exp

import pytest

from scripts import portfolio_spot_inputs as inputs
from scripts.portfolio_extension import START, STOP
from src.backtest.lower_turnover import Candle
from src.backtest.portfolio_breadth import (
    ARMS, BASKET, CAPITAL, DAY, HedgedWeek, STEP, SYMBOLS, WEEK, features, orders, settlements, simulate, throttle,
)


def bar(price):
    return Candle(price, price, price, price)


def context():
    tape = {START - i * DAY - STEP: bar(100 * exp(-.01 * i + .002 * (i % 2))) for i in range(31)}
    futures = {s: tape.copy() for s in SYMBOLS}
    spot = {s: {START - STEP: bar(99)} for s in SYMBOLS}
    spot.update({s: {START - i * DAY: bar(100 - i) for i in (1, 8, 31)} for s in BASKET})
    rates = {s: {t: .0001 for t in settlements(s, START - WEEK - 1, START - 1)} for s in SYMBOLS}
    return futures, rates, spot


def test_predecision_only_and_no_double_allocation():
    prices, rates, spots = context()
    state = features(START, prices, rates, spots)
    for tape in (*prices.values(), *spots.values()):
        tape[START] = bar(.01)
        tape[START + STEP] = bar(1000000)
    for tape in rates.values():
        tape[START] = -.1
    assert features(START, prices, rates, spots) == state
    assert state["breadth"] == 1
    state["eth_leads"] = True
    state["sides"] = {"BTC": -1, "ETH": 1}
    combined = orders(state, "combined", .5)
    assert [(o.asset, o.rule, o.weight) for o in combined] == [
        ("BTC", "basis", .1), ("ETH", "direction", .3), ("SOL", "basis", .1)]
    for policy in ARMS:
        trades = orders(state, policy, 1)
        assert sum(o.weight for o in trades) <= 1
        assert len({o.asset for o in trades}) == len(trades)


def test_missing_breadth_is_not_treated_as_a_vote():
    prices, rates, spots = context()
    del spots[BASKET[0]][START - DAY]
    with pytest.raises(KeyError):
        features(START, prices, rates, spots)


def test_hedge_cash_funding_and_fees():
    state = features(START, *context())
    rates = {s: {t: .0001 for t in settlements(s, START, START + WEEK)} for s in SYMBOLS}
    data = {s: {t: bar(100.) for t in range(START, START + WEEK, STEP)} for s in SYMBOLS}
    week = HedgedWeek(START, data, rates, data)
    path = simulate([(week, state)], "carry", "stress", START, STOP)
    assert path["trades"] == 3 and path["hosting"] == 20
    assert path["cagr"] is None and path["dd_pct"] > 0
    reserved = 0
    for trade in path["fills"]:
        q = trade["quantity"]
        reserved += q * (trade["entry"] * 1.00045 + trade["spot_entry"] * 1.0007)
        assert trade["funding"] == pytest.approx(-20 * q * .01)
        assert trade["net"] == pytest.approx(trade["perp_net"] + trade["spot_net"])
        assert trade["gross"] == 0
    assert .99 * CAPITAL < reserved <= CAPITAL
    assert path["balance"] == pytest.approx(CAPITAL - 20 + sum(t["net"] for t in path["fills"]))
    del data["SOL"][START + STEP * 10]
    with pytest.raises(KeyError):
        simulate([(HedgedWeek(START, data, rates, data), state)], "carry", "stress", START, STOP)


def test_drawdown_hysteresis():
    assert throttle(0, .07) == (3, .1)
    assert throttle(3, .061) == (3, .1)
    assert throttle(3, .059) == (2, .25)
    assert throttle(2, .02) == (1, .5)
    assert throttle(1, .019) == (0, 1.)


def test_spot_microseconds_and_gaps(monkeypatch):
    t = START
    row = [t * 1000, 100, 101, 99, 100, 1, (t + STEP) * 1000 - 1]
    monkeypatch.setattr(inputs, "rows", lambda *_: [row])
    assert dict(inputs.candles(None, "test", t, t + STEP, STEP))[t].close == 100
    with pytest.raises(ValueError):
        list(inputs.candles(None, "test", t, t + 2 * STEP, STEP))
    row[0] = t
    with pytest.raises(ValueError):
        list(inputs.candles(None, "test", t, t + STEP, STEP))
