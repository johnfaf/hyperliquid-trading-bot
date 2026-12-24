from math import fsum

import pytest

from scripts import replay_shared_sma as replay
from scripts.run_paper_pilot import upward_cross
from src.backtest.lower_turnover import Candle


def test_matching_closed_bars_and_no_lookahead():
    h, step = replay.HOUR, replay.STEP
    at = 50 * h
    tape = {at - i * h - step: Candle(100, 101, 99, 100 if i else 101) for i in range(49)}
    tape[at] = Candle(40, 200, 10, 50)
    raw = [dict(s="BTC", i="1h", t=t, T=t+h-1, c=tape[t+h-step].close)
           for t in range(at - 25*h, at, h)]
    assert upward_cross(raw, at)
    assert replay.opportunities({"BTC": tape}, at, at+h)[at][0][0] == "BTC"
    tape[at-step] = Candle(100, 101, 99, 99)
    raw[-1]["c"] = 99
    assert not upward_cross(raw, at)
    assert not replay.opportunities({"BTC": tape}, at, at+h)


def test_gap_terminal_and_both_hit():
    position = {"at": 0, "stop": 98., "target": 104.}
    assert replay.trigger(position, Candle(100, 105, 94, 102), 0) == (98., "both_stop_first")
    assert replay.trigger(position, Candle(94, 105, 94, 102), 1) == (94, "stop_gap")
    assert replay.trigger(position, Candle(101, 105, 94, 102), 24*replay.HOUR) == (101, "time")


def test_shared_cash_funding_reconciliation_and_traces():
    hour = replay.HOUR
    prices = {c: {t: Candle(1000, 1001, 999, 1000) for t in range(0, 9*hour, replay.STEP)}
              for c in ("BTC", "ETH", "SOL")}
    rates = {coin: {0: .1, 8*hour: .001} for coin in prices}
    signals = {0: [(coin, .5) for coin in prices]}
    report, trades = replay.simulate(prices, rates, signals, 0, 9*hour, "thirds")
    assert len(trades) == 3 and 9900 < report["high_used"] <= 10000
    assert 9.9 < report["funding"] < 10.0
    assert report["cash"] == pytest.approx(10000 + fsum(t["net"] for t in trades))
    assert all(t["reason"] == "window_end" for t in trades)
    assert report["dd"] >= -report["net"] / 100
    adjusted, _ = replay.simulate(prices, rates, signals, 0, 9*hour, "volatility")
    assert 1100 < adjusted["high_used"] < 1130
    with pytest.raises(KeyError):
        replay.simulate(prices, {c: {} for c in prices}, signals, 0, 9*hour, "scaled")
