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


def test_staged_capture_copies_flat_book_without_changing_the_source(tmp_path):
    source, destination = (tmp_path / name for name in ("source.db", "snapshot.db"))
    seed(source, "closed")
    calls = []
    snapshot_one(source, destination, check=lambda: calls.append(True), flat_book=True)
    with closing(sqlite3.connect(source)) as origin, closing(sqlite3.connect(destination)) as replica:
        assert paper_book(origin) == paper_book(replica)
    assert calls


def test_staged_capture_never_outputs_a_snapshot_for_an_open_book(tmp_path):
    source, destination = (tmp_path / name for name in ("source.db", "snapshot.db"))
    seed(source, "open")
    with pytest.raises(ValueError, match="not naturally flat"):
        snapshot_one(source, destination, check=lambda: None, flat_book=True)
    assert not destination.exists()
