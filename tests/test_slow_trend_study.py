from contextlib import closing
from dataclasses import replace
import sqlite3

import pytest

from scripts import run_slow_trend_study as runner
from src.backtest.candle_exit_replay import Bar
from src.backtest.slow_trend_study import (
    BAR,
    CHANNEL,
    HOUR,
    HOLD,
    decision,
    features,
    opportunities,
    priced,
)


def trend(n, direction=1):
    values = [200 + direction * 0.3 * i for i in range(n)]
    return [
        Bar(i * BAR, price, price + 0.1, price - 0.1, price, 10.0)
        for i, price in enumerate(values)
    ]


@pytest.mark.parametrize("side", (1, -1))
def test_features_use_only_completed_prefix_and_exclude_current_bar_from_channel(side):
    bars = trend(300, side)
    prefix = features(bars[:260])
    assert prefix[-1][0] == side
    changed = bars[:260] + [
        replace(bar, close=100.0, high=800.0, low=0.1) for bar in bars[260:]
    ]
    assert features(changed)[:260] == prefix
    i = 259
    equal = (
        max(b.high for b in bars[i - CHANNEL : i])
        if side == 1
        else min(b.low for b in bars[i - CHANNEL : i])
    )
    assert features(bars[:i] + [replace(bars[i], close=equal)])[-1][0] == 0


def test_controls_complete_before_the_signal_and_never_overlap_sleeve_or_other_controls():
    bars = trend(170)
    points = [(int(i in (70, 73, 120, 145)), 1, 0.02) for i in range(len(bars))]
    rows, counts = opportunities(bars, points, 30 * BAR, 150 * BAR)
    assert [r["entry"] for r in rows] == [71, 121]
    assert counts == {
        "signals": 4,
        "matched": 2,
        "overlapping": 1,
        "crosses_boundary": 1,
    }
    windows = []
    for r in rows:
        assert r["control"] % 6 == r["entry"] % 6
        assert r["control"] + HOLD < r["entry"] - 1
        for start in (r["entry"], r["control"]):
            window = set(range(start, start + HOLD + 1))
            assert all(not (window & prior) for prior in windows)
            windows.append(window)


def test_entry_exit_costs_and_observed_funding_are_applied_in_correct_direction():
    bars = trend(30)
    funding = {t: (t + 1000, 0.0001) for t in range(bars[0].t, bars[-1].t, HOUR)}
    long = priced(bars, 1, 13, 1, funding, "stress")
    short = priced(bars, 1, 13, -1, funding, "stress")
    assert long["funding"] > 0 > short["funding"]
    assert long["fees"] > 0 and short["fees"] > 0
    assert priced(bars, 1, 13, 1, {}, "gross")["net"] > long["net"]
    assert priced(bars, 1, 13, 1, funding, "base")["net"] > long["net"]


def test_runner_locks_window_before_holdout_access(monkeypatch):
    visited = []

    def capture(db, label, coin, start, end, offline):
        assert runner.pinned(db, "protocol")["primary"] == "BTC"
        assert bool(runner.pinned(db, "holdout_lock")) is (label == "holdout")
        visited.append((label, coin))
        return [
            Bar(t, 100.0, 101.0, 99.0, 100.0, 1.0) for t in range(start, end, BAR)
        ], {}

    def fake_study(*_):
        return {
            "results": {
                "stress": {
                    "net": 0.0,
                    "closed": 0,
                    "pairs": 0,
                    "without_best": 0.0,
                    "passive": 0.0,
                    "quarterly": [0.0] * 4,
                    "net_band": None,
                    "paired_lift_band": None,
                }
            }
        }, []

    monkeypatch.setattr(runner, "capture", capture)
    monkeypatch.setattr(runner, "study", fake_study)
    with closing(sqlite3.connect(":memory:")) as db:
        report, _ = runner.run(db)
    assert visited == [
        ("calibration", "BTC"),
        ("calibration", "ETH"),
        ("holdout", "BTC"),
        ("holdout", "ETH"),
    ]
    assert report["decision"]["state"] == "not_qualified"


def test_historical_funding_keeps_delayed_exchange_time_and_rejects_conflict():
    delayed = {"coin": "BTC", "time": HOUR + 14 * 60_000, "fundingRate": ".0001"}
    first = {"coin": "BTC", "time": 1000, "fundingRate": ".0002"}
    assert runner.capture_funding("BTC", 0, 2 * HOUR, lambda _: [first, delayed]) == [
        [0, 1000, 0.0002],
        [HOUR, delayed["time"], 0.0001],
    ]
    with pytest.raises(ValueError, match="conflicting funding"):
        runner.capture_funding(
            "BTC",
            0,
            2 * HOUR,
            lambda _: [first, delayed, {**delayed, "fundingRate": ".0003"}],
        )


def test_high_win_count_with_no_positive_pnl_cannot_qualify():
    metrics = {
        "results": {
            "stress": {
                "net": -1.0,
                "closed": 50,
                "wins": 42,
                "pairs": 30,
                "without_best": -2.0,
                "passive": -10.0,
                "quarterly": [1.0, -2.0, 1.0, -1.0],
                "net_band": [-8.0, 10.0],
                "paired_lift_band": [-2.0, 4.0],
            }
        }
    }
    report = decision(metrics, metrics, metrics)
    assert (
        report["state"] == "not_qualified"
        and not report["paper_approval"]
        and not report["live_approval"]
    )
