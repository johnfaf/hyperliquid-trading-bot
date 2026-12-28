from contextlib import closing
import sqlite3

import pytest

from scripts.capture_vps_staged_paper import snapshot_one
from scripts.recovery_bundle import paper_book


def seed(path, status):
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE paper_account(id INTEGER PRIMARY KEY, balance REAL, total_pnl REAL,
                                       total_trades INTEGER, winning_trades INTEGER);
            CREATE TABLE paper_trades(id INTEGER PRIMARY KEY, coin TEXT, side TEXT, status TEXT,
                entry_price REAL, exit_price REAL, size REAL, leverage REAL, pnl REAL,
                opened_at TEXT, closed_at TEXT);
            INSERT INTO paper_account VALUES(1, 1000, 3, 1, 1);
        """)
        db.execute("""INSERT INTO paper_trades VALUES(1, 'BTC','long',?,100,103,1,1,3,
                   '2026-05-01T00:00:00Z','2026-05-01T00:01:00Z')""", (status,))


@pytest.mark.parametrize("status", ("closed", "open"))
def test_staged_capture_copies_the_trades_without_changing_the_source(tmp_path, status):
    source, destination = (tmp_path / name for name in ("source.db", "snapshot.db"))
    seed(source, status)
    calls = []
    snapshot_one(source, destination, check=lambda: calls.append(True), paper=True)
    with closing(sqlite3.connect(source)) as origin, closing(sqlite3.connect(destination)) as replica:
        assert paper_book(origin) == paper_book(replica)
    assert calls


def test_staged_capture_never_outputs_a_snapshot_without_a_paper_account(tmp_path):
    source, destination = (tmp_path / name for name in ("source.db", "snapshot.db"))
    seed(source, "open")
    with closing(sqlite3.connect(source)) as db, db:
        db.execute("DELETE FROM paper_account")
    with pytest.raises(ValueError, match="cannot be read"):
        snapshot_one(source, destination, check=lambda: None, paper=True)
    assert not destination.exists()
