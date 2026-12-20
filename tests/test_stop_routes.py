"""Synthetic data only. Exercise both the historical and public recorder paths."""
from contextlib import closing
import sqlite3

import numpy as np
import pytest

from scripts import replay_stop_routes as replay
from scripts import run_stop_routes_shadow as shadow
from scripts.replay_pilot_execution import cross, trade
from src.backtest.exit_protection import STEP, WEEK
from src.backtest.lower_turnover import Candle


def test_cost_hurdle_and_volatility_clamps():
    prior = [100.] * 288 + [100.1]
    quiet = replay.features(prior, .01, 1, 5)
    fast = replay.features(prior, .08, 1, .5)
    assert not quiet["urgent"] and fast["urgent"]
    assert quiet["stop"] == .02 and fast["stop"] == .06
    assert not replay.features(prior, .03, -1, .5)["urgent"]
    assert replay.choice("ETH", "asset", quiet) == "taker"
    assert replay.choice("SOL", "asset", fast) == "post_cross"
    assert replay.choice("BTC", "adaptive", fast) == "taker"
    assert replay.choice("ETH", "hybrid", quiet) == "taker"
    with pytest.raises(ValueError):
        replay.features(prior[1:], .03, 1, .5)


def case(side=1):
    row = dict(at=STEP, end=3 * STEP, symbol="SOL", side=side, weight=.5,
               reason="weekly", half=.005, frozen={"stop": .035, "urgent": False})
    return row, {t: Candle(100, 100, 100, 100) for t in range(0, 4 * STEP, STEP)}


@pytest.mark.parametrize("side", [1, -1])
def test_stop_reference_and_gap(side):
    row, tape = case(side)
    tape[STEP] = Candle(100, 101.9, 98.1, 100)
    buffered = trade(row, .11, tape, {}, True, "taker", hourly=True)
    shifted = trade(row, .11, tape, {}, True, "taker", from_fill=True, hourly=True)
    assert buffered["end"] == STEP and buffered["reason"] == "stop"
    assert shifted["reason"] == "weekly"
    _, hi, lo = replay.mark_leg(row, buffered, tape, {}, .005, 4, True)
    assert len(hi) == 1 and lo[0] == buffered["net"]
    p = 100 - side * 5
    tape[2 * STEP] = Candle(p, 200, 5, p)
    gap = trade(row, .11, tape, {}, True, "taker", from_fill=True, hourly=True)
    assert gap["exit"] == cross(p, -side, .005, 4)
    _, hi, lo = replay.mark_leg(row, gap, tape, {}, .005, 4, True)
    assert len(hi) == 1  # no highs or lows after the opening gap


def test_no_chase_on_exit_and_reserve_cash():
    row, tape = case()
    row["end"] = 2 * STEP
    assert trade(row, .11, tape, {}, True, "post_cross") == {"miss": "exit_due"}
    arms = replay.week([row], {"SOL": tape}, {"SOL": {}}, False, hourly=True,
                       balances={"model:taker": replay.initial(99)})
    assert len(arms) == 40
    orders, path = arms["model:taker"]
    assert 97 < orders[0]["qty"] * orders[0]["entry"] < 99
    replay.account(replay.initial(99), STEP, orders, path)
    with pytest.raises(ValueError, match="unfunded"):
        replay.account(replay.initial(95), STEP, orders, path)
    with pytest.raises(ValueError, match="allocations"):
        replay.week([row, row], {}, {}, True)


def test_common_clock_includes_open_drawdown_and_realized_cash():
    first = dict(reason="weekly", posted="none", route="taker", qty=1, entry=20,
                 gross=3, fees=.2, funding=.8, net=2)
    second = dict(first, net=1, gross=2)
    path = replay.weekly_path([(first, (0, np.array([4, 3]), np.array([-2, -7]))),
                               (second, (1, np.array([2, 4]), np.array([-3, -1])))])
    assert [a.tolist() for a in path] == [[4, 5, 6, 3], [-2, -10, 1, 3]]
    book = replay.initial(100)
    replay.account(book, STEP, [first, second], path)
    assert book["cash"] == 103 and book["peak"] == 106
    assert book["max_dd"] == pytest.approx(100 * 15 / 105)


def test_record_before_entry_once_and_settle_separately(monkeypatch):
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(shadow.SCHEMA)
        reg = dict(start=0, end=2 * WEEK)
        reads = []
        monkeypatch.setattr(shadow, "freeze", lambda w: reads.append(w) or [])
        monkeypatch.setattr(shadow, "now", lambda: shadow.SCAN)
        shadow.tick(db, reg, shadow.SCAN - 1)
        shadow.tick(db, reg, shadow.SCAN)
        shadow.tick(db, reg, shadow.SCAN + 1000)
        assert reads == [0]
        monkeypatch.setattr(shadow, "now", lambda: WEEK + shadow.ENTRY)
        with pytest.raises(ValueError, match="late decision"):
            shadow.tick(db, reg, WEEK + shadow.SCAN)
        with pytest.raises(ValueError, match="missed entry"):
            shadow.tick(db, reg, WEEK + 4 * STEP)
        assert db.execute("SELECT count(*) FROM results").fetchone() == (1,)
        assert shadow.last_books(db) == {"pilot": {}, "shared": {}}
        db.execute("UPDATE results SET books='{}'")
        with pytest.raises(ValueError, match="settlement"):
            shadow.last_books(db)
        db.execute("UPDATE decisions SET committed=0")
        with pytest.raises(ValueError, match="invalid decision"):
            shadow.read_decision(db, 0)


def test_registration_pins_code_and_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(shadow, "ROOT", tmp_path)
    pin = tmp_path / ".archive-sha256"
    pin.write_text("a" * 64)
    path = tmp_path / "study"
    assert not shadow.run(path, "register")["orders_enabled"]
    assert shadow.run(path, "report")["captured"] == 0
    with pytest.raises(FileExistsError):
        shadow.run(path, "register")
    pin.write_text("b" * 64)
    with pytest.raises(ValueError, match="changed study"):
        shadow.run(path, "tick")


def test_hourly_settlement_rejects_missing_evidence():
    plan = dict(coin="ETH", side=-1, anchor=2000, unit=60, week=0, weight=.5)
    prior = [2000] * 289
    frozen = [dict(plan=plan, prior_closes=prior, observed=shadow.SCAN, bid=1999, ask=2001, half=1,
                   frozen=replay.features(prior, .03, -1, 10))]
    prices = [dict(s="ETH", i="5m", t=t, T=t + STEP - 1, o=2000, h=2001, l=1999, c=2000)
              for t in range(0, WEEK, STEP)]
    rates = {str(t): .0001 for t in range(0, WEEK, shadow.HOUR)}
    market = {"ETH": dict(prices=prices, rates=rates, exits=[])}
    results = shadow.evaluate(0, frozen, market, {"pilot": {}, "shared": {}})
    for scope in ("pilot", "shared"):
        assert len(results[scope]) == 40
        book = results[scope]["model:taker"]
        assert book["funding"] < 0 < book["fees"]
        assert book["cash"] == pytest.approx(book["capital"] + book["gross"] - book["fees"] - book["funding"])
    del rates["0"]
    with pytest.raises(ValueError, match="funding"):
        shadow.evaluate(0, frozen, market, {})
    frozen[0]["observed"] = shadow.ENTRY
    with pytest.raises(ValueError, match="changed decision"):
        shadow.evaluate(0, frozen, market, {})
