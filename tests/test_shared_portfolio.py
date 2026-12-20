from contextlib import closing
from datetime import UTC, datetime
import json
import sqlite3

import pytest

from scripts import run_portfolio_shadow as recorder
from src.backtest.exit_protection import STEP, WEEK, settlements
from src.backtest.lower_turnover import Candle, utc
from src.backtest.shared_portfolio import (
    CAPITAL, SYMBOLS, allocate, begin, bills, charge, new_book, opportunities, play, step, summarize,
)

T = int(datetime(2024, 1, 1, tzinfo=UTC).timestamp() * 1000)


def candle(v):
    return Candle(v, v, v, v)


def warmup():
    return {s: {"days": [100 + i for i in range(31)], "blocks": [129 + i / 6 for i in range(7)]}
            for s in SYMBOLS}


def test_correlation_uses_position_direction_and_never_reallocates_idle_seats():
    signals = {"BTC": {"side": 1, "sigma": .04}, "ETH": {"side": 1, "sigma": .04}}
    same = allocate("guarded", signals, {"BTCETH": 1}, 0)
    signals["ETH"]["side"] = -1
    opposite = allocate("guarded", signals, {"BTCETH": 1}, 0)
    assert same["BTC"] < opposite["BTC"] < .2
    assert allocate("guarded", signals, {"BTCETH": 1}, .06)["BTC"] == pytest.approx(opposite["BTC"] / 2)
    assert allocate("guarded", signals, {"BTCETH": 1}, .08) == {}
    assert allocate("selected", {"BTC": signals["BTC"]}, {}, 0) == {"BTC": 1 / 3}


def test_open_all_sides_against_one_balance_and_mark_combined_risk():
    b = new_book("quarter", "stress", [T])
    signals, pairs = opportunities(T, warmup())
    signals["SOL"]["side"] = -1
    weights = begin(b, T, signals, pairs)
    assert weights == {"BTC": .1, "ETH": .1, "SOL": .05}
    assert b["cash"] == 9980 and b["paid"] == 20
    bars = {s: Candle(130, 143, 117, 130) for s in SYMBOLS}
    assert not step(b, T + STEP, bars, {})
    assert b["max_open"] == 3 and .249 < b["max_used"] <= .25
    assert .048 < b["dd"] < .051
    with pytest.raises(ValueError, match="overlapping"):
        begin(b, T, signals, pairs)
    due = T + 2 * STEP
    for pos in b["positions"].values():
        pos["out"] = due
    rows = step(b, due, {s: candle(125) for s in SYMBOLS}, {"ETH": .001, "SOL": .001})
    assert len(rows) == 3
    assert rows[1]["funding"] > 0 > rows[2]["funding"]
    assert all(x["net"] == pytest.approx(x["gross"] - sum(x[k] for k in
               ("slippage", "spread", "fees", "funding"))) for x in rows)
    assert summarize(b, rows, [])["balance"] == pytest.approx(9980 + sum(x["net"] for x in rows))


def test_halt_has_latency_and_cannot_prevent_gap_or_stop_monthly_costs():
    book = new_book("guarded", "base", [T + WEEK])
    sig, pairs = opportunities(T, warmup())
    begin(book, T, sig, pairs)
    bars = {s: Candle(130, 130, 100, 100) for s in SYMBOLS}
    assert not step(book, T + STEP, bars, {})
    assert book["halted"] == T + 2 * STEP
    assert not step(book, T + 2 * STEP, {s: candle(99) for s in SYMBOLS}, {})
    rows = step(book, T + 3 * STEP, {s: candle(80) for s in SYMBOLS}, {})
    assert len(rows) == 3 and all(row["exit_time"] == utc(T + 3 * STEP) for row in rows)
    assert book["dd"] > .1 and book["cash"] < CAPITAL * .9
    before = book["cash"]
    assert not begin(book, T + WEEK, sig, pairs)
    assert book["cash"] == before - 20
    assert not book["positions"]


def test_month_end_bills_do_not_skip_february():
    start = int(datetime(2024, 1, 31, tzinfo=UTC).timestamp() * 1000)
    due = bills(start, 3)
    assert [utc(t)[:10] for t in due] == ["2024-01-31", "2024-02-29", "2024-03-31"]
    b = new_book("weekly", "stress", due)
    charge(b, due[-1])
    assert b["cash"] == 9940 and b["paid"] == 60


def test_forward_no_repeated_or_late_requests_and_sealed(monkeypatch):
    reg = {"start": T, "end": T + 52 * WEEK}
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(recorder.SCHEMA)
        db.execute("INSERT INTO cursor VALUES (1,?)", (recorder.encode(recorder.initial(reg)),))
        monkeypatch.setattr(recorder, "now", lambda: T + 45000)
        monkeypatch.setattr(recorder, "observe", lambda *_: {"bars": {}, "funding": {}, "warmup": warmup()})
        recorder.tick(db, reg, T)
        monkeypatch.setattr(recorder, "observe", lambda *_: pytest.fail("no duplicate or late calls"))
        recorder.tick(db, reg, T + 90000)
        stats = recorder.status(db, reg, T + STEP)
        assert stats["sealed"] and "books" not in stats and stats["weeks_recorded"] == 1
        with pytest.raises(ValueError, match="sealed"):
            recorder.final(db, reg, T + STEP)
        with pytest.raises(ValueError, match="no backfill"):
            recorder.tick(db, reg, T + 3 * STEP)
        db.execute("UPDATE observations SET committed = NULL")
        with pytest.raises(ValueError, match="receipt"):
            recorder.read_cursor(db)


def test_forward_cursor_reproduces_and_catches_feed_or_receipt_changes(monkeypatch):
    reg = {"start": T, "end": T + 52 * WEEK}
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(recorder.SCHEMA)
        db.execute("INSERT INTO cursor VALUES (1,?)", (recorder.encode(recorder.initial(reg)),))
        quiet = {s: {"days": [130] * 31, "blocks": [130] * 7} for s in SYMBOLS}

        def observe(cursor, _reg):
            t = cursor["due"]
            return {"bars": {}, "funding": {}, "warmup": quiet if t < reg["end"] else None}

        monkeypatch.setattr(recorder, "observe", observe)
        monkeypatch.setattr(recorder, "now", lambda: t + 1000)
        for t in range(T, reg["end"] + 1, WEEK):
            recorder.tick(db, reg, t)
        result = recorder.final(db, reg, reg["end"] + STEP)
        assert result["results"]["quarter"]["balance"] == CAPITAL - 240
        db.execute("UPDATE observations SET payload=? WHERE t=?", (json.dumps(
            {"bars": {}, "funding": {}, "warmup": warmup()}), T))
        with pytest.raises(ValueError, match="replay mismatch"):
            recorder.final(db, reg, reg["end"] + STEP)


def test_forward_rejects_missing_marks_and_nonfinal_bars(monkeypatch):
    reg = {"start": T, "end": T + 52 * WEEK}
    cursor = recorder.initial(reg)
    recorder.transition(cursor, reg, {"bars": {}, "funding": {}, "warmup": warmup()})
    with pytest.raises(ValueError, match="incomplete"):
        recorder.transition(cursor, reg, {"bars": {}, "funding": {}, "warmup": None})
    monkeypatch.setattr(recorder, "query", lambda *_args, **_kw: [[T, 1, 1, 1, 1, 0, T + STEP - 1]])
    with pytest.raises(ValueError, match="misaligned"):
        recorder.candles("BTC", T, STEP, 1)


def test_forward_and_offline_same_week_with_cash_carry_and_early_exit():
    reg = {"start": T, "end": T + 52 * WEEK}
    cursor = recorder.initial(reg)
    obs = warmup()
    signals, pairs = opportunities(T, obs)
    recorder.transition(cursor, reg, {"bars": {}, "funding": {}, "warmup": obs})
    rows = {s: [] for s in recorder.TRACK}
    frames = {s: {} for s in SYMBOLS}
    rates = {s: {u: .0001 for u in settlements(s, T, T + WEEK - STEP)} for s in SYMBOLS}
    for u in range(T + STEP, T + WEEK, STEP):
        assert cursor["due"] == u + STEP
        bars = {s: candle(125 if s == "SOL" and u == T + 2 * STEP else 130) for s in SYMBOLS}
        for s in SYMBOLS:
            frames[s][u] = bars[s]
        quiet = {s: {"days": [130] * 31, "blocks": [130] * 7} for s in SYMBOLS}
        data = {"bars": bars, "funding": {s: rates[s][u] for s in SYMBOLS if u in rates[s]},
                "warmup": quiet if u + STEP == T + WEEK else None}
        cursor = json.loads(recorder.encode(cursor))
        for policy, fills in recorder.transition(cursor, reg, data).items():
            rows[policy].extend(fills)
    for policy, book in cursor["books"].items():
        replay = play(frames, rates, [(T, signals, pairs)], policy, "stress", [T], T + WEEK)
        assert book["cash"] == replay["balance"]
        assert book["dd"] * 100 == replay["drawdown_pct"]
        assert rows[policy] == replay["fills"]
    assert rows["quarter"][0]["reason"] == "early"
    assert any(row["funding"] > 0 for row in rows["quarter"])
