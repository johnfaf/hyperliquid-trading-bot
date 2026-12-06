from contextlib import closing
from datetime import date, time, timedelta
import json

import pytest

from scripts import run_spy_recovery_forward as spy
from src.backtest.capital_stock import ENTRY_OFFSET_MS, Quote


START = date(2026, 12, 7)
END = "2026-12-20"


def sessions():
    return [(i, str(day), spy.ms(day, time(9, 30)), spy.ms(day, time(16)))
            for i, day in enumerate(START + timedelta(days=j) for j in (0, 1, 2, 3, 4, 7, 8, 9, 10))]


def close(db, rows, i, price, prior, action=False):
    now = rows[i][3] + spy.DELAY
    with db:
        db.execute("INSERT INTO daily VALUES(?,?,?,?,?)", (i, now, price, prior, action))
        spy.assess_close(db, i, now, END)


class Feed:
    def __init__(self):
        self.queried = []

    def quote(self, symbol, at):
        self.queried.append((symbol, at))
        price = {1: 100., 2: 100.5, 4: 101.}.get(self.idx, 100.)
        return Quote(at + 2000, price - .01, price, 100., 100.)


def capture(db, rows, feed, i, lag=spy.DELAY + 500):
    target = rows[i][2] + ENTRY_OFFSET_MS
    feed.idx = i
    spy.capture_quote(db, feed, rows[i], lambda: target + lag)


def test_forward_missed_signal_does_not_fetch_an_entry_quote(tmp_path):
    rows, feed = sessions(), Feed()
    with closing(spy.connect(tmp_path / "spy.db")) as db, db:
        db.executemany("INSERT INTO sessions VALUES(?,?,?,?)", rows)
        capture(db, rows, feed, 1)
        assert not feed.queried
        close(db, rows, 0, 98., 100.)
        capture(db, rows, feed, 1, lag=1)
        assert not feed.queried
        capture(db, rows, feed, 1, lag=spy.GRACE + 500)
        assert not feed.queried
        capture(db, rows, feed, 1)
        assert len(feed.queried) == 1
        capture(db, rows, feed, 1)
        assert len(feed.queried) == 1


def test_same_exit_recovery_is_decided_at_later_close_and_paired_outcomes_are_final(tmp_path):
    rows, feed = sessions(), Feed()
    with closing(spy.connect(tmp_path / "spy.db")) as db, db:
        db.executemany("INSERT INTO sessions VALUES(?,?,?,?)", rows)
        close(db, rows, 0, 98., 100.)
        capture(db, rows, feed, 1)
        capture(db, rows, feed, 2)
        assert len(feed.queried) == 1  # Not yet approved by the next close.
        close(db, rows, 1, 99., 98.)
        assert db.execute("SELECT state FROM recovery").fetchone() == ("enter",)
        capture(db, rows, feed, 2)
        close(db, rows, 2, 97., 99.)
        assert db.execute("SELECT state FROM decisions WHERE seq=2").fetchone() == ("occupied",)
        close(db, rows, 3, 99., 97.)
        capture(db, rows, feed, 4)
        spy.finalize(db, rows[4][3] + spy.DELAY)
        assert db.execute("SELECT count(*) FROM results").fetchone() == (0,)
        close(db, rows, 4, 101., 99.)
        spy.finalize(db, rows[4][3] + spy.DELAY)
        result = db.execute("SELECT payload FROM results WHERE seq=0").fetchone()[0]
        parsed = json.loads(result)
        assert parsed[spy.ARMS[0]]["exit_ms"] == parsed[spy.ARMS[1]]["exit_ms"]
        assert parsed[spy.ARMS[0]]["stress"] > parsed[spy.ARMS[1]]["stress"]
        spy.finalize(db, rows[5][3])
        assert db.execute("SELECT payload FROM results WHERE seq=0").fetchone() == (result,)


@pytest.mark.parametrize("action,expected", [(True, "corporate_action_cash_not_modeled"),
                                            (False, "corporate_action_or_close_missing")])
def test_missing_or_distributed_cash_is_not_synthetic_pnl(tmp_path, action, expected):
    rows = sessions()
    with closing(spy.connect(tmp_path / "spy.db")) as db, db:
        db.executemany("INSERT INTO sessions VALUES(?,?,?,?)", rows)
        close(db, rows, 0, 98., 100.)
        close(db, rows, 1, 98., 98.)
        close(db, rows, 2, 98., 98., action)
        close(db, rows, 3, 99., 98.)
        if action:
            close(db, rows, 4, 100., 99.)
        spy.finalize(db, rows[4][3] + spy.GRACE + 1)
        result = json.loads(db.execute("SELECT payload FROM results").fetchone()[0])
        assert all(v["state"] == "unmeasured" and v["reason"] == expected and v["net"] is None
                   for v in result.values())


def test_corporate_action_ratio_uses_matching_bar_vintages():
    class FakeBars:
        def bars(self, _start, _end, mode, *, symbols):
            assert symbols == ("SPY",)
            return {"SPY": {START: 99., START + timedelta(days=1): 100.} if mode == "all"
                    else {START: 100., START + timedelta(days=1): 100.}}

    assert spy.pair_prices(FakeBars(), START + timedelta(days=1), START) == (100., 100., True)


def test_calendar_freeze_rejects_duplicates_and_digest_changes(tmp_path):
    class FakeCalendar(Feed):
        idx = 0

        def get(self, url, args):
            assert url == spy.CALENDAR
            start, end = (date.fromisoformat(args[k]) for k in ("start", "end"))
            return [{"date": str(d), "open": "09:30", "close": "16:00"}
                    for d in (start + timedelta(days=i) for i in range((end - start).days + 1)) if d.weekday() < 5]

        def bars(self, start, end, _mode, *, symbols):
            return {"SPY": {start.date(): 99., end.date(): 100.}}

    with closing(spy.connect(tmp_path / "spy.db")) as db:
        now = spy.ms(START - timedelta(days=1), time(15))
        manifest = spy.register(db, FakeCalendar(), now, 90)
        assert manifest["start"] == str(START)
        assert spy.lookup(db)["live_approval"] is False
        assert not db.execute("SELECT 1 FROM decisions").fetchone()
        db.execute("UPDATE sessions SET opens=opens+1 WHERE seq=0")
        with pytest.raises(ValueError, match="schedule mismatch"):
            spy.lookup(db)
