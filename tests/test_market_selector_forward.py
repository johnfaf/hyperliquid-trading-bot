"""Only synthetic public market samples; no remote calls."""
from contextlib import closing
from hashlib import sha256
import json
import sqlite3

import pytest

from scripts import run_market_selector as watcher

HOUR, STEP, DAY = watcher.HOUR, watcher.STEP, watcher.DAY


def day(t):
    return {c: {"bars": [dict(s=c, i="5m", t=u, T=u+STEP-1, o=100, h=101, l=99, c=100)
                         for u in range(t, t+DAY, STEP)],
                "rates": {str(u): 0.0 for u in range(t, t+DAY, HOUR)}} for c in watcher.COINS}


def seed():
    return dict(cutoff=watcher.END, frozen=watcher.fit([], watcher.END), records=[])


def test_no_late_or_duplicate_orders_and_no_silent_gaps(monkeypatch):
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(watcher.SCHEMA)
        start = watcher.END
        reg = dict(start=start, end=start+DAY)
        monkeypatch.setattr(watcher, "capture", lambda *a: [100] * 48 + [101])
        monkeypatch.setattr(watcher, "now", lambda: start+STEP)
        with pytest.raises(ValueError, match="late"):
            watcher.tick(db, reg, seed(), start)
        assert not db.execute("SELECT * FROM log").fetchall()
        monkeypatch.setattr(watcher, "now", lambda: start + HOUR + 100)
        watcher.tick(db, reg, seed(), start+HOUR)
        watcher.tick(db, reg, seed(), start+HOUR)
        assert db.execute("SELECT count(*) FROM log").fetchone()[0] == 2
        record = watcher.get(db, "decision", start+HOUR)
        assert record["BTC"]["actions"]["sma"] == "sma"
        assert record["BTC"]["actions"]["walk"] is None
        monkeypatch.setattr(watcher, "now", lambda: start + DAY + 3 * STEP)
        bad = day(start)
        bad["SOL"]["rates"].pop(str(start))
        monkeypatch.setattr(watcher, "market", lambda t: bad)
        with pytest.raises(ValueError, match="funding"):
            watcher.tick(db, reg, seed(), watcher.now())
        assert watcher.get(db, "market", start) is None
        monkeypatch.setattr(watcher, "market", day)
        watcher.tick(db, reg, seed(), watcher.now())
        report = watcher.get(db, "score", start+DAY)
        assert len(report["missed"]) == 23 and not report["clean"]
        assert report["books"]["sma"]["marked_open"] == 3 and report["records"] == []
        assert report["books"]["walk"]["cash"] == 10000
        db.execute("UPDATE log SET payload='{}' WHERE kind='decision'")
        with pytest.raises(ValueError, match="changed"):
            watcher.get(db, "decision", start+HOUR)


def test_seed_binding_and_month_roll(tmp_path, monkeypatch):
    (tmp_path / ".archive-sha256").write_text("a"*64)
    monkeypatch.setattr(watcher, "ROOT", tmp_path)
    state = tmp_path / "study"
    raw = json.dumps(seed()).encode()
    source = tmp_path / "source.json"
    source.write_bytes(raw)
    monkeypatch.setattr(watcher, "SEED", sha256(raw).hexdigest())
    monkeypatch.setattr(watcher, "capture", lambda *a: [100]*49)
    start = watcher.END + 31 * DAY - HOUR
    monkeypatch.setattr(watcher, "now", lambda: start-123)
    assert not watcher.run(state, "register", source)["orders_enabled"]
    for offset in (0, HOUR):
        monkeypatch.setattr(watcher, "now", lambda: start+offset+51_000)
        assert watcher.run(state, "tick")["missed"] == 0
    with closing(sqlite3.connect(state / "records/ledger.sqlite")) as db:
        assert watcher.get(db, "model", start)["cutoff"] == watcher.END
        assert watcher.get(db, "model", start+HOUR)["cutoff"] == start+HOUR
    (state / "seed.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="changed"):
        watcher.run(state, "tick")


def test_capture_rejects_active_candle(monkeypatch):
    rows = [dict(t=t, T=t+HOUR-1, c=10, s="BTC", i="1h") for t in range(0, 49*HOUR, HOUR)]
    monkeypatch.setattr(watcher, "post", lambda _: rows)
    assert len(watcher.capture("BTC", 49*HOUR)) == 49
    rows[-1]["T"] += 1
    with pytest.raises(ValueError, match="hourly"):
        watcher.capture("BTC", 49*HOUR)
