"""Causal boundaries, shared accounting and selector controls."""
import pytest

from scripts import replay_market_selector as replay
from scripts.replay_shared_sma import HOUR, STEP, simulate, trigger
from src.backtest import market_selector as policy
from src.backtest.lower_turnover import Candle


def test_regimes_and_completed_levels_only():
    assert policy.observe(list(range(100, 149)), 0)["regime"] == "uptrend"
    assert policy.observe(list(range(200, 151, -1)), 0)["regime"] == "downtrend"
    assert policy.observe([100.] * 49, 0)["regime"] == "sideways"
    bounce = [110.] * 25 + [90.] * 23 + [95.]
    r = policy.observe(bounce, 0)
    assert r["regime"] == "recovery" and r["cross"]
    assert policy.decide(r, "selector") == "sma"
    with pytest.raises(ValueError):
        policy.observe(bounce[1:], 0)
    t = 49 * HOUR
    tape = {i * HOUR - STEP: Candle(c, c, c, c) for i, c in enumerate(bounce, 1)}
    prices = dict.fromkeys(policy.COINS, tape)
    frozen = replay.inputs(prices, t, t+HOUR)
    tape[t] = Candle(999, 5000, 1, 1)
    assert frozen == replay.inputs(prices, t, t+HOUR)


def sample(n, edge, key="uptrend:breakout"):
    return [dict(at=i, end=i+1, key=key, net_bps=edge) for i in range(n)]


def test_cost_floor_cash_and_current_signals_only():
    row = dict(at=100, regime="uptrend", momentum="breakout", cross=True)
    assert policy.decide(row, "selector") == "breakout"
    for data in ([], sample(29, 500), sample(30, 4.99), sample(30, -1)):
        assert policy.decide(row, "walk", policy.fit(data, 100)) is None
    fitted = policy.fit(sample(30, 5) + sample(30, 10, "uptrend:sma"), 100)
    assert policy.decide(row, "cost", fitted) == "breakout"
    assert policy.decide(row, "walk", fitted) == "sma"
    assert policy.decide(dict(row, cross=False), "walk", fitted) == "breakout"
    assert policy.decide(dict(row, regime="sideways"), "walk", fitted) is None
    down = dict(row, regime="downtrend", momentum="breakdown", cross=False)
    assert policy.decide(down, "selector") == "breakdown"
    with pytest.raises(ValueError, match="future"):
        policy.decide(dict(row, at=99), "walk", fitted)


def test_no_open_or_future_training_labels():
    first = replay.TEST
    data = [dict(at=first-2*HOUR, end=first-STEP, net_bps=10, key="uptrend:sma")]
    fitted = replay.calibrate(data, first, first)[first]
    data += [dict(at=first-HOUR, end=first, net_bps=1000, key="uptrend:sma"),
             dict(at=first+HOUR, end=first+2*HOUR, net_bps=-500, key="uptrend:sma")]
    assert replay.calibrate(data, first, first)[first] == fitted
    with pytest.raises(ValueError, match="unfinished"):
        policy.fit(data, first)
    assert not policy.fit(data, first+policy.WINDOW+3*HOUR)["estimates"]


def test_short_stop_and_gap_and_dual_hit():
    p = dict(at=0, side=-1, stop=102, target=96)
    assert trigger(p, Candle(103, 104, 95, 100), STEP) == (103, "stop_gap")
    assert trigger(p, Candle(100, 104, 95, 100), STEP) == (102, "both_stop_first")
    assert trigger(p, Candle(100, 101, 95, 100), STEP) == (96, "target")


def test_short_funding_is_received_and_costs_are_charged():
    tape = {t: Candle(100, 100, 100, 100) for t in range(0, 2*HOUR, STEP)}
    prices, rates = {"SOL": tape}, {"SOL": {0: .05, HOUR: .001}}
    row, trades = simulate(prices, rates, {0: [("SOL", -1.)]}, 0, 2*HOUR, "scaled", hourly=True)
    p, = trades
    assert p["side"] == -1 and p["price"] < 100 < p["exit"]
    assert p["funding"] == pytest.approx(-p["qty"] * .1)
    assert p["gross"] < 0 < p["fees"]
    assert row["net"] == pytest.approx(p["gross"]-p["funding"]-p["fees"])
    with pytest.raises(ValueError, match="duplicate"):
        simulate(prices, rates, {0: [("SOL", -1.), ("SOL", 1.)]}, 0, 2*HOUR, "scaled")
