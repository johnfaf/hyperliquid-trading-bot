from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
import sqlite3

import pytest

from scripts import run_pressure_forward as runner
from scripts.pressure_bars import Bar, START, load, ms
from scripts.replay_pressure_equity import candle_decision, candle_fill, replay
from src.backtest.momentum_short_costs import (
    DAY, DELAY, Frame, HORIZON, HOUR, MAKER_FEE, MINUTE, SLOT_MS, available_at, passive_qty, post,
)
from src.backtest.pressure_shadow import CAPITAL, account, decide, grid, settle

T = 100 * HOUR + 10 * MINUTE
CHECK = T + DELAY - 2000
REV = "b" * 40


def path():
    def q(at, mid):
        return Frame(at, "feed", mid - .5, mid + .5, 50_000., 50_000., at - 1200, at - 1000, 3., 7.)
    target = T + DELAY
    last = available_at(target)
    first = available_at(T)
    tape = {at: q(at, 50_000.) for at in range(first, target + MINUTE + SLOT_MS, SLOT_MS)}
    tape[first - HORIZON] = q(first - HORIZON, 50_100.)
    tape[last] = q(last, 49_980.)
    tape[target + SLOT_MS] = q(target + SLOT_MS, 49_980.)
    tape[T + HORIZON + SLOT_MS] = q(T + HORIZON + SLOT_MS, 49_800.)
    return tape


def test_pressure_quantity_and_exit_depth():
    tape = path()
    choice = decide(tape.get, T)
    assert choice["state"] == "post"
    limit = choice["limit"]
    result = settle(tape.get, T, choice, CAPITAL, "stress")
    qty = result["quantity"]
    unit = limit * (1 + MAKER_FEE / 1e4)
    assert qty * unit <= CAPITAL < (qty + .00001) * unit
    assert qty == round(qty, 5)
    assert qty * unit > 9999
    assert result["net"] == pytest.approx(qty * (limit - 49800.5 * 1.0004) - result["fees"])
    at = T + HORIZON + SLOT_MS
    tape[at] = replace(tape[at], ask_usd=100.)
    assert settle(tape.get, T, choice, CAPITAL, "base")["state"] == "unmeasured_exit_depth"
    for at in range(T + DELAY + SLOT_MS, T + DELAY + MINUTE + SLOT_MS, SLOT_MS):
        tape[at] = replace(tape[at], bid_usd=100.)
    assert post(tape.get, T + DELAY)[0] == "filled_proxy"
    assert settle(tape.get, T, choice, CAPITAL, "base")["state"] == "expired"
    assert passive_qty(limit, 2 * CAPITAL) >= qty * 2
    with pytest.raises(ValueError):
        passive_qty(limit, float("nan"))


@pytest.fixture
def lab(tmp_path):
    state = tmp_path / "study"
    runner.register(state, REV, T - 5 * MINUTE)
    with closing(runner.connect(state / "shadow.db", "rw")) as db, closing(sqlite3.connect(":memory:")) as feed:
        feed.execute("""CREATE TABLE frames(at,session,bid,ask,bid_usd,ask_usd,
                     book_venue_ms,book_received_ms,buy,sell,coin,state)""")
        feed.executemany("INSERT INTO frames VALUES(?,?,?,?,?,?,?,?,?,?,'BTC','ready')",
                         [tuple(vars(q).values()) for q in path().values()])
        info = runner.verify(state, db, CHECK)
        yield state, db, feed, info


def test_seal_and_scheduled_horizon(lab):
    state, db, _, info = lab
    assert info["start_ms"] == T and info["end_ms"] == T + 60 * DAY
    slots = list(grid(T, info["end_ms"]))
    assert len(slots) == 2880
    assert all(t // HOUR == (t + runner.SETTLE_AFTER) // HOUR for t in slots)
    assert all(t + runner.SETTLE_AFTER < u for t, u in zip(slots, slots[1:]))
    with pytest.raises(FileExistsError):
        runner.register(state, REV, T)
    with pytest.raises(ValueError, match="sealed"):
        runner.finalize(db, info, T)
    with pytest.raises(ValueError, match="unsettled"):
        runner.finalize(db, info, info["end_ms"])
    (state / "registration.json").write_text(json.dumps({**info, "initial_usd": 20000}))
    with pytest.raises(ValueError, match="registration"):
        runner.verify(state, db, T)


def test_durable_decision_precedes_fill_and_is_not_recomputed(lab):
    state, db, feed, info = lab
    runner.tick(db, feed, info, lambda: CHECK - 2000)
    assert runner.status(db, info, CHECK)["recorded"] == 0
    for _ in range(2):
        runner.tick(db, feed, info, lambda: CHECK)
    raw, = db.execute("SELECT payload FROM decisions").fetchone()
    decision = json.loads(raw)
    assert max(row[0] for row in decision["frames"]) == available_at(T + DELAY)
    assert decision["choice"]["quantity"]["stress"] > .19
    assert runner.status(db, info, CHECK)["timely"] == 1
    feed.execute("DELETE FROM frames WHERE at<=?", (T + DELAY,))
    runner.tick(db, feed, info, lambda: T + runner.SETTLE_AFTER - 1)
    assert runner.status(db, info, CHECK)["settled"] == 0
    with closing(runner.connect(state / "shadow.db", "rw")) as reopened:
        for _ in range(2):
            runner.tick(reopened, feed, info, lambda: T + runner.SETTLE_AFTER)
        assert runner.status(reopened, info, T + HORIZON)["settled"] == 1
        runner.tick(reopened, feed, info, lambda: CHECK + 25 * MINUTE)
        prior = json.loads(reopened.execute("SELECT payload FROM outcomes").fetchone()[0])
        assert prior["equity"]["base"] > prior["equity"]["stress"] > CAPITAL
        latest = json.loads(reopened.execute("SELECT payload FROM decisions ORDER BY t DESC").fetchone()[0])
        assert latest["equity"] == prior["equity"]
        assert latest["choice"]["state"] == "missing_signal"
        short_test = {**info, "end_ms": T + 25 * MINUTE}
        report = runner.finalize(reopened, short_test, short_test["end_ms"])
        assert report["measured"]["stress"]["trades"] == 1


@pytest.mark.parametrize("late_commit", [True, False])
def test_no_backfill_after_downtime_or_late_commit(lab, late_commit):
    _, db, feed, info = lab
    if late_commit:
        times = iter((CHECK, CHECK, T + DELAY))
        runner.tick(db, feed, info, lambda: next(times))
    runner.tick(db, feed, info, lambda: T + runner.SETTLE_AFTER)
    assert runner.status(db, info, T + HORIZON)["missed"] == 1
    row = json.loads(db.execute("SELECT payload FROM outcomes").fetchone()[0])
    assert row["equity"]["stress"] == CAPITAL and row["results"]["stress"]["state"] == "missed_deadline"
    stats = account([(T, row["results"]["stress"])])
    assert stats["unknown"] == 1 and not stats["complete"] and stats["trades"] == 0


def test_minute_proxy_is_causal_compounds_and_checks_the_next_open():
    def bar(px):
        return Bar(px, px, px, px, 100., 35.)
    bars = {T - HORIZON - MINUTE: bar(50_100), T - MINUTE: bar(50_000), T: bar(49_980)}
    signal = candle_decision(bars, T)
    assert signal["state"] == "post" and signal["limit"] == 49_980.5
    bars[T + DELAY] = bar(50_000)
    assert candle_fill(bars, T, signal, CAPITAL, "base", False)["state"] == "post_rejected"
    bars[T + DELAY] = bar(49_980)._replace(high=49_990)
    assert candle_fill(bars, T, signal, CAPITAL, "base", True)["state"] == "expired"
    bars[T + HORIZON] = bar(49_500)
    pair = replay([T, T + HOUR], lambda _: signal,
                  lambda t, d, e, m: candle_fill(bars, T, d, e, m, False))
    assert pair["base"]["fills"][1]["quantity"] > pair["base"]["fills"][0]["quantity"]
    assert pair["base"]["net"] > pair["stress"]["net"] > 0
    assert pair["base"]["closed_drawdown_pct"] == 0
    bars[T] = bars[T]._replace(taker_buy_usd=41.)
    assert candle_decision(bars, T)["state"] == "skip"


def test_missing_and_tampered_history_are_not_scored(tmp_path):
    path = tmp_path / "x.json"
    path.write_bytes(b"[]")
    manifest = {"from_ms": ms(START), "until_ms": ms(START) + MINUTE,
                "files": {"x.json": {"sha256": sha256(path.read_bytes()).hexdigest()}}}
    meta = tmp_path / "manifest.json"
    meta.write_text(json.dumps(manifest))
    digest = sha256(meta.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="incomplete"):
        load(tmp_path, digest)
    path.write_bytes(b"[1]")
    with pytest.raises(ValueError, match="checksum"):
        load(tmp_path, digest)
