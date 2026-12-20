from math import exp, isclose

import numpy as np
import pytest

from scripts.run_portfolio_walk import verify
from src.backtest.exit_protection import DAY, STEP, WEEK, settlements
from src.backtest.lower_turnover import Candle
from src.backtest.portfolio_paths import (
    CAPITAL, MarketWeek, annual, evaluate, metrics, replay, sample_index, stress_paths,
)
from src.backtest.portfolio_selection import (
    CANDIDATES, CASH, MIN_ACTIVE, TRAIN, Order, candidates, choose, risk_weights,
)
from src.backtest.shared_portfolio import SYMBOLS

T = 2000 * DAY


def fixed(v):
    return Candle(v, v, v, v)


def historical(changes):
    prices = {T - 30 * DAY - STEP: fixed(100)}
    value = 100
    for i, change in enumerate(changes):
        value *= exp(change)
        prices[T - (29 - i) * DAY - STEP] = fixed(value)
    return prices


def test_past_only_signal_and_shock_veto():
    tape = historical([-.002, .012] * 15)
    prices = dict.fromkeys(SYMBOLS, tape)
    before = candidates(prices, T)
    assert before[0] == "trend" and len(before[1]["risk"]) == 3
    assert sum(x.weight for x in before[1]["risk"]) <= .6
    prices["BTC"][T] = fixed(1)
    prices["BTC"][T + STEP] = fixed(10000)
    assert candidates(prices, T) == before
    shock = historical([.005, .012] * 14 + [.01, .18])
    state, orders = candidates(dict.fromkeys(SYMBOLS, shock), T)
    assert state == "shock" and not orders["mix"] and not orders["regime"]


def test_pair_converges_and_uses_equal_dollars():
    common = [.01, -.01] * 15
    prices = {s: historical([v + (i - 1) * (.002 if j >= 23 else 0.)
                             for j, v in enumerate(common)]) for i, s in enumerate(SYMBOLS)}
    long, short = candidates(prices, T)[1]["pair"]
    assert (long.asset, long.side, short.asset, short.side) == ("BTC", 1, "SOL", -1)
    assert long.weight == short.weight and long.days == short.days == 3


def test_fade_only_extreme_range_move():
    for side in (1, -1):
        tape = historical([.01, -.01] * 14 + [side * .02, side * .02])
        orders = candidates(dict.fromkeys(SYMBOLS, tape), T)[1]["fade"]
        assert len(orders) == 3 and all(o.side == -side and o.days == 2 for o in orders)


def test_signed_correlations_and_strength_caps():
    moves = dict.fromkeys(SYMBOLS, [.01, .02, -.01])
    sigma = dict.fromkeys(SYMBOLS, .04)
    strength = {"BTC": 1.5, "ETH": 1., "SOL": 1.}
    same = risk_weights({"BTC": 1, "ETH": 1}, moves, sigma, strength, 7)
    opp = risk_weights({"BTC": 1, "ETH": -1}, moves, sigma, strength, 7)
    assert same["ETH"] < same["BTC"] < opp["BTC"]
    assert isclose(same["BTC"] / same["ETH"], 1.5)
    low = risk_weights(dict.fromkeys(SYMBOLS, 1), moves, dict.fromkeys(SYMBOLS, .001), strength, 7)
    assert max(low.values()) <= .25 and sum(low.values()) <= .6


def test_walk_forward_is_purged_and_stays_in_cash_on_insufficient_history():
    def row(i):
        return (T + i * WEEK, "trend", {k: (1.01 if k == "direction" else .99, 1.01, .99, .02, True)
                                        for k in CANDIDATES["trend"]})

    history = [row(i) for i in range(TRAIN)]
    cutoff = T + TRAIN * WEEK
    assert choose(history[:-1], cutoff)["chosen"]["trend"] == CASH
    assert choose(history, cutoff)["chosen"] == {"trend": "direction", "range": CASH}
    with pytest.raises(ValueError):
        choose(history, cutoff - 1)
    with pytest.raises(ValueError):
        choose(history[:3] + history[4:], cutoff)
    quiet = [(w, state, {k: (*v[:4], i < MIN_ACTIVE - 1) for k, v in paths.items()})
             for i, (w, state, paths) in enumerate(history)]
    assert choose(quiet, cutoff)["chosen"]["trend"] == CASH


def test_shared_mark_includes_intraweek_high_then_low_and_one_bill():
    data = {u: fixed(100.) for u in range(T, T + WEEK, STEP)}
    data[T + STEP] = Candle(100., 120., 80., 100.)
    rates = {t: .001 for t in settlements("ETH", T, T + WEEK)}
    week = MarketWeek(T, dict.fromkeys(SYMBOLS, data), dict.fromkeys(SYMBOLS, rates))
    orders = [Order("SOL", 1, .5, "direction", 2), Order("ETH", -1, .5, "direction", 3)]
    trades, high, low = evaluate(week, orders, CAPITAL, "base", T + DAY)
    assert len(trades) == 2 and high[0] > 1900 and low[0] < -1900
    assert trades[0]["funding"] > 0 > trades[1]["funding"]
    assert low[-1] == pytest.approx(sum(t["net"] for t in trades) - 20)
    result = replay([(T, week, orders)], "base", T, T + WEEK, 1, True)
    assert result["hosting"] == 20 and result["dd_pct"] > 30
    assert result["balance"] == pytest.approx(CAPITAL - 20 + sum(x["net"] for x in result["fills"]))
    with pytest.raises(ValueError, match="duplicate"):
        evaluate(week, [orders[0]] * 2, CAPITAL, "base")
    with pytest.raises(ValueError, match="excess"):
        evaluate(week, [orders[0], orders[1]._replace(weight=.6)], CAPITAL, "base")
    with pytest.raises(ValueError, match="reference"):
        verify(result, {**result, "drawdown_pct": -1})


def test_joint_paths_keep_intrabar_losses_and_pay_every_invoice():
    factors = metrics(CAPITAL, np.array([2000, 0]), np.array([-1000, 0]))
    assert factors[3] == pytest.approx(.25)
    idx = sample_index(52, count=10)
    assert np.array_equal(idx, sample_index(52, count=10))
    assert np.all(np.diff(idx.reshape(-1, 4), axis=1) % 52 == 1)
    stats = stress_paths([factors] * 52, idx, 12)
    assert stats["dd_breach_pct"] == 100 and stats["loss_pct"] == 100
    assert stats["target_pct"] == 0 and stats["cagr_p05_p50_p95"][1] == pytest.approx(-2.4)
    assert annual(12100, 24) == pytest.approx(10)
