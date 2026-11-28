from contextlib import closing
from dataclasses import replace
import sqlite3

import pytest

from scripts import run_trend_pullback_study as runner
from src.backtest.candle_exit_replay import Bar
from src.backtest.slow_trend_study import BAR, HOUR
from src.backtest.trend_pullback_study import metrics, retest


@pytest.mark.parametrize("side", (1, -1))
def test_retest_requires_a_completed_confirmation_and_enters_next_bar(side):
    favorable = 100.0 + side
    baseline = [
        Bar(i * BAR, favorable, favorable + 0.3, favorable - 0.3, favorable, 5.0)
        for i in range(8)
    ]
    touching = {"low": 100.0} if side == 1 else {"high": 100.0}
    baseline[2] = replace(baseline[2], **touching)
    assert retest(baseline, 1, 7, side, 100.0) == (3, "confirmed")
    baseline[3] = replace(baseline[3], open=100.0)
    assert retest(baseline, 1, 7, side, 100.0) == (None, "opening_gap_invalidated")
    baseline[1] = replace(baseline[1], close=100.0)
    assert retest(baseline, 1, 7, side, 100.0) == (None, "closed_through_level")


def test_late_retest_does_not_enter_beyond_expiry_or_common_exit():
    bars = [Bar(i * BAR, 101.0, 103.0, 100.1, 101.0, 5.0) for i in range(8)]
    bars[4] = replace(bars[4], low=99.0)
    assert retest(bars, 1, 7, 1, 100.0) == (None, "expired_without_retest")
    assert retest(bars, 4, 5, 1, 100.0) == (None, "expired_without_retest")


def test_paired_lift_separates_better_timing_from_avoided_opportunities():
    def one(price, time):
        return {
            "decision_ms": time,
            "side": 1,
            "retest_ms": time if price else None,
            "immediate": {"stress": {"net": -2.0, "fees": 1.0, "funding": 0.0}},
            "retest": {"stress": {"net": price, "fees": 1.0, "funding": 0.0}},
        }

    result = metrics([one(1.0, 0), one(0.0, BAR)], "stress", 0, 10 * BAR)
    assert result["opportunities"] == 2 and result["retest"]["closed"] == 1
    assert result["lift"] == 5.0
    assert result["lift_from_retiming_filled_opportunities"] == 3.0
    assert result["lift_from_skips"] == 2.0


def test_only_unscheduled_funding_hours_can_be_padded():
    candles = [
        [str(i * BAR), "100", "101", "99", "100", "5", str((i + 1) * BAR - 1)]
        for i in range(4)
    ]
    funding = [["12", "8", ".0001"], [str(8 * HOUR + 35), "8", "-.0002"]]
    result = runner.normalize(candles, funding, 0, 4 * BAR)
    assert result["funding"][1] == [HOUR, HOUR, 0.0]
    assert result["funding"][8] == [8 * HOUR, 8 * HOUR + 35, -0.0002]
    with pytest.raises(ValueError, match="missing scheduled funding"):
        runner.normalize(candles, funding[:1], 0, 4 * BAR)
    with pytest.raises(ValueError, match="ambiguous"):
        runner.normalize(
            candles, [funding[0], ["1000", "8", ".0001"], funding[1]], 0, 4 * BAR
        )


def test_binance_holdout_is_not_requested_until_protocol_is_sealed(monkeypatch):
    requests = []

    def fake_capture(db, label, asset, begin, stop, offline):
        assert runner.pinned(db, "protocol")["venue"] == "Binance USD-M archive"
        assert bool(runner.pinned(db, "holdout_lock")) is (label == "holdout")
        requests.append((label, asset))
        return [], {}

    def fake_entries(*_):
        return {
            "results": {
                "stress": {
                    "retest": {"closed": 0, "without_best": 0.0},
                    "lift": 0.0,
                    "retest_net_band": None,
                    "lift_band": None,
                }
            }
        }, []

    monkeypatch.setattr(runner, "capture", fake_capture)
    monkeypatch.setattr(runner, "compare_entries", fake_entries)
    with closing(sqlite3.connect(":memory:")) as db:
        report, _ = runner.experiment(db)
    assert requests == [
        (phase, symbol)
        for phase in ("calibration", "holdout")
        for symbol in runner.COINS
    ]
    assert report["decision"]["verdict"] == "not_qualified"
