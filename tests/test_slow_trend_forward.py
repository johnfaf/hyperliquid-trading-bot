from contextlib import closing
import json
import sqlite3

import pytest

from scripts import run_slow_trend_forward as runner
from src.backtest.slow_trend_forward import (
    BAR,
    CONTEXT_BARS,
    HOLD,
    HOUR,
    STRESS,
    execution,
    read_feature_input,
    read_quote,
    replay,
)


def candles(slot):
    return [
        {
            "t": stamp,
            "T": stamp + BAR - 1,
            "s": "BTC",
            "i": "4h",
            "o": str(100 + i),
            "h": str(100.2 + i),
            "l": str(99.8 + i),
            "c": str(100 + i),
            "v": "1",
        }
        for i, stamp in enumerate(range(slot - CONTEXT_BARS * BAR, slot, BAR))
    ]


def raw_quote(stamp, *, bid="99", ask="100"):
    return {
        "coin": "BTC",
        "time": stamp,
        "levels": [[{"px": bid, "sz": "3"}], [{"px": ask, "sz": "4"}]],
    }


def quote(slot, price=100.0):
    return {
        "exchange_ms": slot + 200,
        "received_ms": slot + 300,
        "bid": price - 0.1,
        "ask": price + 0.1,
        "bid_size": 5.0,
        "ask_size": 5.0,
    }


def test_signal_input_rejects_missing_duplicate_or_incomplete_last_candle():
    slot = 300 * BAR
    rows = candles(slot)
    assert runner.setup(read_feature_input(rows, "BTC", slot))["signal"] == 1
    for invalid in (
        rows[:-1],
        [*rows, rows[0]],
        [*rows[:-1], {**rows[-1], "T": slot + BAR}],
    ):
        with pytest.raises(ValueError):
            read_feature_input(invalid, "BTC", slot)


def test_stale_predecision_crossed_and_late_books_are_not_fills():
    booked = read_quote(raw_quote(1100), "BTC", 1000, 1050, 1200)
    assert booked["bid"] == 99.0 and booked["ask_size"] == 4.0
    cases = [
        (raw_quote(1000), 1050, 1200),
        (raw_quote(1100), 1050, 6200),
        (raw_quote(1100, bid="101"), 1050, 1200),
        (raw_quote(91_100), 1050, 91_200),
    ]
    for book, as_of, received in cases:
        with pytest.raises(ValueError):
            read_quote(book, "BTC", 1000, as_of, received)


def test_cutoff_funding_known_or_unpriced_and_actual_spread_attributed():
    entry, exit_ = quote(BAR), quote(BAR + HOUR, 103.0)
    # The entry-hour settlement predates our quote. The exit-hour one was paid while held.
    funds = {BAR: (BAR + 10, 0.01), BAR + HOUR: (BAR + HOUR + 40, 0.0002)}
    quoted = execution(entry, exit_, 1, funds, 0.0)
    stressed = execution(entry, exit_, 1, funds, STRESS)
    assert quoted["entry_px"] == entry["ask"] and quoted["exit_px"] == exit_["bid"]
    assert quoted["funding"] == pytest.approx(quoted["quantity"] * 100.0 * 0.0002)
    assert quoted["mid_move"] - quoted["spread_and_extra_cost"] - quoted[
        "fees"
    ] - quoted["funding"] == pytest.approx(quoted["net"])
    assert 0 < stressed["net"] < quoted["net"]
    assert execution(entry, exit_, 1, {BAR: funds[BAR]}, 0.0)["net"] is None
    assert execution(entry, {**exit_, "bid_size": 0.0001}, 1, funds, 0.0) is None


def test_missing_scheduled_exit_cannot_be_backfilled_and_blocks_later_signal():
    start = BAR
    exit_ = start + HOLD * BAR
    observations = {
        start: {"signal": -1, "quote": quote(start)},
        exit_ + BAR: {"signal": 1, "quote": quote(exit_ + BAR)},
    }
    result, trace = replay(observations, {}, start, exit_ + BAR, exit_ + 30 * BAR)
    assert [t["state"] for t in trace] == ["entry_observed", "unresolved_exit"]
    assert result["open_sleeve"] and result["unresolved_exit"]
    assert result["coverage"]["blocked_signals"] == 1
    assert result["results"]["quoted"]["net_closed"] is None


def test_exit_does_not_reuse_the_sleeve_at_same_slot_and_end_is_respected():
    start = BAR
    exit_ = start + HOLD * BAR
    seen = {
        start: {"signal": 1, "quote": quote(start)},
        exit_: {"signal": -1, "quote": quote(exit_, 103.0)},
    }
    projected = {hour: (hour, 0.0) for hour in range(start, exit_ + HOUR, HOUR)}
    result, trace = replay(seen, projected, start, exit_, exit_ + BAR)
    assert result["exits_observed"] == 1 and not result["open_sleeve"]
    assert result["coverage"]["blocked_signals"] == 1
    assert result["results"]["quoted"]["wins"] == 1
    assert trace[-1]["quoted"]["exit_px"] == seen[exit_]["quote"]["bid"]
    result, trace = replay(seen, projected, start, exit_ - BAR, exit_)
    assert result["coverage"]["outside_full_horizon"] == 1
    assert not trace


def test_capture_latches_decision_before_quote_and_restarts_do_not_resample():
    slot = 500 * BAR
    calls = []
    with closing(sqlite3.connect(":memory:")) as db:
        runner.initialize(db)

        def feed(query):
            calls.append(query["type"])
            if query["type"] == "candleSnapshot":
                return candles(slot)
            seen = json.loads(db.execute("SELECT receipt FROM decisions").fetchone()[0])
            assert seen["signal"] == 1 and seen["decision_received_ms"] == slot + 1000
            return raw_quote(slot + 1000)

        kwargs = {"clock": lambda: slot + 1000, "delay": lambda _: None}
        assert runner.capture_slot(db, feed, "BTC", slot, **kwargs) == "book_captured"
        assert (
            runner.capture_slot(db, feed, "BTC", slot, **kwargs) == "already_reserved"
        )
        assert calls == ["candleSnapshot", "l2Book"]
        with pytest.raises(ValueError, match="reconstructed"):
            runner.capture_slot(db, feed, "BTC", slot, clock=lambda: slot + 91_000)


def test_manifest_and_funding_are_immutable(monkeypatch):
    with closing(sqlite3.connect(":memory:")) as db:
        runner.initialize(db)
        manifest = runner.arm_or_read(db, 100, True)
        assert manifest["start_ms"] == BAR
        assert runner.arm_or_read(db, BAR + 10, True) == manifest
        report, _ = runner.report(db, manifest, 101)
        assert report["state"] == "awaiting_first_slot"
        assert (
            report["market_observations"]["BTC"]["results"]["stress"]["net_closed"]
            is None
        )
        assert not report["paper_approval"] and not report["live_approval"]
        runner.record_funding(db, "BTC", {0: (125, 0.0002)})
        with pytest.raises(ValueError, match="changed"):
            runner.record_funding(db, "BTC", {0: (399, 0.0002)})
        assert db.execute("SELECT observed FROM funding").fetchone() == (125,)
        monkeypatch.setattr(runner, "fingerprint", lambda: "changed")
        with pytest.raises(ValueError, match="another source"):
            runner.arm_or_read(db, BAR, False)
