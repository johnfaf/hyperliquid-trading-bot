from contextlib import closing
from dataclasses import replace
from datetime import UTC, date, datetime
import sqlite3

import pytest

from scripts import capture_btc_entry_timing_shadow as shadow
from scripts import run_btc_entry_timing_lab as runner
from scripts import verify_btc_entry_timing_lab as verifier
from src.backtest.candle_exit_replay import Bar, Decision
from src.backtest.entry_timing_lab import (
    BAR_MS,
    DAY_MS,
    HOUR_MS,
    holdout,
    outcome,
    replay,
)


def fixture_bars(n):
    return [Bar(i * BAR_MS, 100.0, 100.2, 99.8, 100.0, 10.0) for i in range(n)]


def test_all_arms_share_the_same_exit_with_only_causal_entry_parameters():
    bars = fixture_bars(25)
    decisions = [
        Decision(int(i in (1, 2, 23)), 0.0, 0.01, "choppy") for i in range(len(bars))
    ]
    funding = {bar.t: (bar.t, 0.0001) for bar in bars if bar.t % HOUR_MS == 0}
    rows = replay(bars, decisions, [2.0] * len(bars), funding, 0, 25 * BAR_MS)
    assert [r["state"] for r in rows] == [
        "paired",
        "shared_sleeve_reserved",
        "fold_boundary",
    ]
    row = rows[0]
    assert row["signal_at_ms"] == bars[2].t and row["scheduled_exit_ms"] == bars[18].t
    baseline, delay, limit = (
        row["outcomes"]["stress"][key]
        for key in ("immediate", "wait_one", "retracement")
    )
    assert baseline["entry_bar_ms"] == bars[2].t < delay["entry_bar_ms"] == bars[3].t
    assert baseline["exit_price"] == delay["exit_price"]
    assert limit["state"] == "expired_unfilled" and limit["pnl"] == 0.0
    assert row["outcomes"]["stress"]["skip"]["pnl"] == 0.0
    changed = bars[:2] + [
        replace(b, high=120.0, low=80.0, close=110.0) for b in bars[2:]
    ]
    changed_row = replay(
        changed, decisions, [2.0] * len(bars), funding, 0, 25 * BAR_MS
    )[0]
    feature_keys = ("signal_at_ms", "signal_close", "prior_atr", "volume_ratio", "side")
    assert {k: row[k] for k in feature_keys} == {
        k: changed_row[k] for k in feature_keys
    }


@pytest.mark.parametrize("side", (1, -1))
def test_retracement_requires_trade_through_and_expires_after_two_bars(side):
    bars = fixture_bars(20)
    target = 100.0 - side * 0.25
    clearance = target * (1 - side * 0.0012)
    field = "low" if side == 1 else "high"
    for i in (1, 2):
        bars[i] = replace(bars[i], **{field: clearance})
    bars[3] = replace(bars[3], **{field: clearance - side * 0.01})
    funding = {bar.t: (bar.t, 0.0) for bar in bars if bar.t % HOUR_MS == 0}
    assert (
        outcome(bars, 1, 17, side, 100.0, 1.0, funding, "retracement", 12)["state"]
        == "expired_unfilled"
    )
    bars[2] = replace(bars[2], **{field: clearance - side * 0.01})
    shot = outcome(bars, 1, 17, side, 100.0, 1.0, funding, "retracement", 12)
    assert (
        shot["state"] == "modeled_fill"
        and shot["entry_price"] == target
        and shot["entry_bar_ms"] == bars[2].t
    )


def test_unknown_intra_bar_fill_time_cannot_earn_an_ambiguous_funding_rebate():
    bars = fixture_bars(24)
    bars[4] = replace(bars[4], low=90.0)
    funding = {bar.t: (bar.t + 1000, 0.0) for bar in bars if bar.t % HOUR_MS == 0}
    funding[bars[4].t] = (bars[4].t + 1000, -0.001)
    assert (
        outcome(bars, 4, 20, 1, 100.0, 1.0, funding, "retracement", 5)["funding"] == 0.0
    )
    funding[bars[4].t] = (bars[4].t + 1000, 0.001)
    assert (
        outcome(bars, 4, 20, 1, 100.0, 1.0, funding, "retracement", 5)["funding"] > 0.0
    )


def test_folds_freeze_before_holdout_fetch_and_report_no_candidate(monkeypatch):
    now = datetime(2026, 11, 28, 16, tzinfo=UTC)
    end = date(2026, 11, 28)
    visited = []

    def market(db, name, start, finish, offline):
        assert not offline
        assert runner.pinned(db, "protocol")
        if name == "holdout_market":
            assert runner.pinned(db, "selection")["calibration"]["selected"] == "skip"
        visited.append(name)
        return [
            Bar(t, 100.0, 100.2, 99.8, 100.0, 10.0)
            for t in range(start - runner.WARMUP * BAR_MS, finish, BAR_MS)
        ], {}

    monkeypatch.setattr(runner, "market", market)
    with closing(sqlite3.connect(":memory:")) as db:
        report, _ = runner.run(db, end, now, False)
        assert visited == ["calibration_market", "holdout_market"]
        assert report["holdout"]["verdict"] == "no_calibration_candidate"
        assert not report["paper_approval"] and not report["live_approval"]
        with pytest.raises(ValueError, match="dates or source"):
            runner.register(db, date(2026, 11, 27), now, False)


def test_uncertain_holdout_never_qualifies_an_empty_sample():
    result = holdout([], "wait_one", 0, 21 * DAY_MS)
    assert result["verdict"] == "insufficient_sample"
    assert result["cases"]["stress"]["wait_one"]["net"] is None


def test_cross_runtime_verifier_requires_exact_discrete_decisions():
    verifier.compare(
        {"fills": 1, "pnl": -0.32}, {"fills": 1, "pnl": -0.320000000000002}
    )
    with pytest.raises(ValueError, match="fills"):
        verifier.compare({"fills": 1}, {"fills": 2})
    with pytest.raises(ValueError, match="pnl"):
        verifier.compare({"pnl": -0.32}, {"pnl": -0.31})


def test_shadow_records_real_arrival_time_and_does_not_replace_earlier_quote(
    monkeypatch,
):
    end = 60 * DAY_MS
    cutoff = end + BAR_MS
    now = cutoff + 1000
    calls = []

    def book(query):
        calls.append(query)
        return {
            "coin": "BTC",
            "time": now,
            "levels": [[{"px": "99.9", "sz": "1"}], [{"px": "100", "sz": "2"}]],
        }

    def bars(coin, first, stop):
        assert (coin, first, stop) == ("BTC", end, cutoff)
        return {end: (100.0, 100.2, 99.8, 100.0, 10.0)}

    def evidence(_, key):
        return {
            "protocol": {
                "protocol": runner.PROTOCOL,
                "source_sha256": "fixed",
                "end_ms": end,
            },
            "selection": {"calibration": {"selected": "skip"}},
            "calibration_market": {
                "bars": [
                    [t, 100.0, 100.2, 99.8, 100.0, 10.0]
                    for t in range(end - 200 * BAR_MS, end, BAR_MS)
                ]
            },
            "holdout_market": {"bars": []},
        }[key]

    monkeypatch.setattr(shadow, "pinned", evidence)
    with closing(sqlite3.connect(":memory:")) as db:
        record, created = shadow.observe(
            db, None, now, get_bars=bars, get_book=book, clock=lambda: now + 5
        )
        assert (
            created
            and record["calibration_pick"] == "skip"
            and record["l2_quote"]["ask"] == 100.0
        )
        assert record["recorded_at_ms"] == now + 5 and record["bar_closed_ms"] == cutoff
        assert not record["order_submitted"] and not record["paper_approval"]
        assert shadow.observe(
            db, None, now, get_bars=bars, get_book=book, clock=lambda: now + 10
        ) == (record, False)
        assert len(calls) == 1
        with pytest.raises(ValueError, match="within two minutes"):
            shadow.observe(db, None, cutoff + 120_001)
