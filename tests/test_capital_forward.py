from contextlib import closing
import json

import pytest

from scripts import run_capital_forward as runner
from src.backtest.capital_crypto import BookFrame, DAY, HOUR, MIN, Motion, Series, continuation_side
from src.backtest.capital_stock import Quote, Session, spy_recovery


def frame(at, mid):
    return BookFrame(at, mid - 0.005, mid + 0.005, 500., 500., 1000.)


def test_continuation_needs_both_spot_venues_and_perp_to_agree():
    assert continuation_side(Motion(.004, .0035, .004, .0001, 1., True)) == 1
    assert continuation_side(Motion(-.004, -.0035, -.004, .0001, 1., True)) == -1
    assert continuation_side(Motion(.004, -.0035, .004, .0001, 1., True)) == 0
    assert continuation_side(Motion(.004, .004, .008, .0001, 1., True)) == 0
    assert continuation_side(Motion(.004, .004, .004, .0001, 1., False)) == 0


def test_spy_recovery_waits_for_next_close_and_keeps_the_same_exit():
    prices = (100., 98., 99., 100., 101., 101., 101.)
    sessions = [Session(f"2026-01-{i+1:02d}", i * DAY, i * DAY + 6 * HOUR,
                        {"SPY": price}, frozenset()) for i, price in enumerate(prices)]
    checked = []

    def quote(symbol, at):
        assert symbol == "SPY"
        checked.append(at)
        return Quote(at + 1_000, 100, 100.01, 100, 100)

    result = spy_recovery(sessions, quote, "2026-01-02", "2026-01-08")
    assert result["paired"] == 1
    assert checked == [2 * DAY + 5 * MIN, 5 * DAY + 5 * MIN, 3 * DAY + 5 * MIN, 5 * DAY + 5 * MIN]


def test_snapshots_need_as_of_observations_and_the_decision_cannot_be_replaced(tmp_path):
    at = 4 * HOUR + MIN
    fs = [frame(at - 15 * MIN, 100), frame(at - 5 * MIN, 100), frame(at, 100.5)]
    with closing(runner.connect(tmp_path / "state.db")) as db:
        for slot in (at, at - 15 * MIN):
            for venue in range(2):
                db.execute("INSERT INTO spot VALUES(?,?,?,?)", (venue, slot, slot - 6000, 100.0))
        db.executemany("INSERT INTO interest VALUES(?,?)", ((at - HOUR, 100), (at - 1000, 98), (at + 1, 120)))
        def row():
            return db.execute("SELECT issued,status,directions FROM decisions WHERE lane='dislocation'").fetchone()

        runner.record_decisions(db, at, Series({f.at: f for f in fs}), lambda: at + 50_000)
        assert row() is None
        runner.record_decisions(db, at, Series({f.at: f for f in fs}), lambda: at + 5000)
        actual = row()
        assert actual[:2] == (at + 5000, "signal")
        assert json.loads(actual[2]) == {"raw_fade": -1, "confirmed_fade": -1}
        runner.record_decisions(db, at, Series({}), lambda: at + 6000)
        assert row() == actual


def test_finalize_waits_for_strict_funding_and_uses_post_decision_quotes(tmp_path):
    issued = 10 * HOUR + MIN
    at, close = issued - 7_000, issued + HOUR
    points = (frame(issued, 103), frame(issued + 5_000, 100), frame(close + 1_000, 99))

    def books(a, b):
        assert a > issued
        return Series({k.at: k for k in points if a <= k.at < b})

    with closing(runner.connect(tmp_path / "state.db")) as db, db:
        db.execute("INSERT INTO decisions VALUES(?,?,?,?,?,?,?)",
                   ("dislocation", at, issued, "signal", close + 15_000, '{"raw_fade":-1,"confirmed_fade":-1}', "{}"))
        runner.finalize(db, close + MIN, books, lambda *args: {})
        assert db.execute("SELECT count(*) FROM outcomes").fetchone() == (0,)
        runner.finalize(db, close + 2 * MIN, books, lambda *args: {11 * HOUR: 0.0})
        stored = json.loads(db.execute("SELECT evidence FROM outcomes").fetchone()[0])
        assert stored["raw_fade"]["entry_ms"] == issued + 5000
        assert stored["raw_fade"]["state"] == "filled"
        runner.finalize(db, close + 31 * MIN, books, lambda *args: {})
        assert db.execute("SELECT count(*) FROM outcomes").fetchone() == (1,)


def test_forward_manifest_is_prospective_and_frozen(tmp_path, monkeypatch):
    with closing(runner.connect(tmp_path / "state.db")) as db:
        first = runner.register(db, MIN, 30)
        assert first["start"] > first["registered_ms"]
        assert first["end"] - first["start"] == 30 * DAY
        assert runner.lookup_manifest(db)["live_approval"] is False
        monkeypatch.setattr(runner, "source_hash", lambda: "changed")
        with pytest.raises(ValueError, match="differs"):
            runner.lookup_manifest(db)
