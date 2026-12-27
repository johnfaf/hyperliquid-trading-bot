from contextlib import closing
import sqlite3
from unittest.mock import Mock

import pytest

from scripts.stop_flat_paper import OpenPaperBook, stop_if_flat


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "bot test.db"
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE paper_trades (status TEXT NOT NULL)")
    return path


def test_open_trade_blocks_both_checks(database):
    with closing(sqlite3.connect(database)) as db:
        db.execute("INSERT INTO paper_trades VALUES ('open')")
        db.commit()
    stop = Mock()
    for callback in (None, stop):
        with pytest.raises(OpenPaperBook):
            stop_if_flat(database, callback)
    stop.assert_not_called()


def test_stop_holds_writer_lock_and_releases_it_even_on_failure(database):
    with closing(sqlite3.connect(database, timeout=0)) as other:
        def stop():
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                other.execute("BEGIN IMMEDIATE")
            raise RuntimeError("stop failed")

        stop_if_flat(database)
        with pytest.raises(RuntimeError, match="stop failed"):
            stop_if_flat(database, stop)
        other.execute("BEGIN IMMEDIATE")


def test_missing_database_is_not_created_and_does_not_stop(tmp_path):
    path = tmp_path / "absent.db"
    stop = Mock()
    with pytest.raises(sqlite3.OperationalError):
        stop_if_flat(path, stop)
    stop.assert_not_called()
    assert not path.exists()


def test_closed_trade_allows_stop(database):
    with closing(sqlite3.connect(database)) as db:
        db.execute("INSERT INTO paper_trades VALUES ('closed')")
        db.commit()
    stop = Mock()
    stop_if_flat(database, stop)
    stop.assert_called_once_with()
