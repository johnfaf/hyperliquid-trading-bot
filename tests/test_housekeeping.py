"""Old rows leave the database a few at a time."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
import sqlite3
import time

import pytest

import config
from src.data import database as db
from src.data import housekeeping
from src.trading.equity_risk import EquityRiskLedger

NOW = datetime(2026, 12, 26, 12, tzinfo=timezone.utc)
OLD = {"polymarket_price_points": "timestamp_ms", "polymarket_market_snapshots": "observed_at_ms", "polymarket_trades": "timestamp_ms",
       "polymarket_tokens": "last_seen_ms", "polymarket_markets": "last_seen_ms", "options_summary_history": "timestamp_ms"}
KEPT = ("data_source_health_history", "strategy_scores", "position_snapshots")


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = tmp_path / "bot.db"
    monkeypatch.setattr(config, "DB_PATH", str(path))
    monkeypatch.setattr(db, "_DB_PATH", str(path))
    monkeypatch.setattr(housekeeping.clock_provider, "utc_now", lambda: NOW)
    db.init_db()
    with sqlite3.connect(path) as conn:
        # As databases of older versions have it.
        for table, when in OLD.items():
            conn.execute(f"CREATE TABLE {table} (what TEXT, {when} INTEGER)")
        conn.execute("INSERT INTO strategies (id, name, description, strategy_type, discovered_at) VALUES (1, 'a', '', 'swing', 'x')")
    return path


def fill(path, hours, rows=1):
    """So many rows of that age in every table."""
    at = NOW - timedelta(hours=hours)
    with sqlite3.connect(path) as conn:
        for n in range(rows):
            stamp = at + timedelta(milliseconds=n)
            ms = int(stamp.timestamp() * 1000)
            for table in OLD:
                conn.execute(f"INSERT INTO {table} VALUES ('a', ?)", (ms,))
            conn.execute("INSERT INTO data_source_health_history (observed_at, source_name, status) VALUES (?, 'a', 'UP')",
                         (stamp.isoformat(),))
            conn.execute("INSERT INTO strategy_scores (strategy_id, timestamp, score) VALUES (1, ?, 0.5)", (stamp.isoformat(),))
            conn.execute("""INSERT INTO position_snapshots (trader_address, timestamp, coin, side, size, entry_price)
                            VALUES ('0xa', ?, 'BTC', 'long', 1, 1)""", (stamp.isoformat(),))


def left(path):
    with sqlite3.connect(path) as conn:
        return [conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in (*OLD, *KEPT)]


def test_only_rows_older_than_their_limit_go(store):
    for hours in (24 * 31, 24 * 3, 36, 23, 1):
        fill(store, hours)

    assert housekeeping.tidy() == {"data_source_health_history": 2, "strategy_scores": 1, "position_snapshots": 1} | dict.fromkeys(OLD, 5)
    assert left(store) == [0] * len(OLD) + [3, 4, 4]
    assert set(housekeeping.tidy().values()) == {0} and left(store) == [0] * len(OLD) + [3, 4, 4]


def test_a_new_database_does_not_have_the_old_tables(store, caplog):
    with sqlite3.connect(store) as conn:
        for table in OLD:
            conn.execute(f"DROP TABLE {table}")
    assert housekeeping.tidy() == dict.fromkeys(KEPT, 0) and "not deleted" not in caplog.text


def test_a_large_backlog_goes_in_steps(store, monkeypatch):
    fill(store, 24 * 40, rows=25)
    fill(store, 1, rows=5)
    monkeypatch.setattr(housekeeping, "STEP_ROWS", 10)

    assert housekeeping._delete_some("polymarket_price_points", "timestamp_ms", "timestamp_ms", int(NOW.timestamp() * 1000)) == 10
    monkeypatch.setattr(housekeeping, "WORK_S", 0)      # No time left
    assert housekeeping.tidy() == {} and left(store) == [20] + [30] * (len(OLD) + len(KEPT) - 1)
    monkeypatch.setattr(housekeeping, "WORK_S", 10)
    housekeeping.tidy()
    assert left(store) == [0] * len(OLD) + [5, 5, 5]


def test_it_waits_while_somebody_reads_for_long(store, monkeypatch, caplog):
    """Otherwise every deletion makes the log beside the database larger, until the disk is full."""
    fill(store, 24 * 40, rows=200)
    log = store.with_name("bot.db-wal")
    monkeypatch.setattr(housekeeping, "STEP_ROWS", 10)
    monkeypatch.setattr(housekeeping, "LOG_BYTES", 200_000)
    caplog.set_level("INFO")
    with closing(sqlite3.connect(store)) as idle, closing(sqlite3.connect(store)) as reader:
        idle.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        reader.execute("BEGIN")
        reader.execute("SELECT 1 FROM strategies").fetchall()
        started = time.monotonic()
        first = sum(housekeeping.tidy().values())
        assert 0 < first < 9 * 200 and "Old rows stay" in caplog.text
        size = log.stat().st_size
        assert 200_000 <= size < 300_000 and housekeeping.tidy() == {} and log.stat().st_size == size
        assert time.monotonic() - started < 5       # Nobody else has to wait with it

        reader.rollback()
        assert first + sum(housekeeping.tidy().values()) == 9 * 200 and log.stat().st_size < 200_000
    assert left(store) == [0] * 9


def test_without_a_log_nothing_waits(store, monkeypatch):
    log = store.with_name("bot.db-wal")
    log.unlink(missing_ok=True)
    assert not housekeeping._log_is_full()
    log.write_bytes(bytes(1000))
    monkeypatch.setattr(housekeeping, "LOG_BYTES", 1000)
    monkeypatch.setattr(config, "DB_BACKEND", "postgres")       # That one is left over from SQLite
    assert not housekeeping._log_is_full()


def test_one_broken_table_does_not_stop_the_others(store, monkeypatch, caplog):
    fill(store, 24 * 40)
    with sqlite3.connect(store) as conn:
        conn.execute("ALTER TABLE data_source_health_history RENAME COLUMN observed_at TO seen_at")
    assert housekeeping.tidy() == {"strategy_scores": 1, "position_snapshots": 1} | dict.fromkeys(OLD, 1)
    assert "data_source_health_history were not deleted" in caplog.text


def test_the_value_of_the_account_is_stored_once_a_minute_and_after_every_close(tmp_path):
    ledger = EquityRiskLedger(tmp_path / "risk.sqlite3")
    def look(second, equity, cash=1_000.0, complete=True):
        ledger.observe("a", now=NOW + timedelta(seconds=second), equity=equity, cash=cash, complete=complete, min_gap_seconds=55)
        return ledger.status("a", now=NOW + timedelta(seconds=second))

    assert look(0, 1_000.0)["samples"] == 1
    assert look(5, 1_001.0)["samples"] == 1
    assert look(10, 995.0, cash=995.0)["equity"] == 995.0       # A trade closed
    assert look(15, None, cash=995.0, complete=False)["reason"] == "equity_quotes_incomplete"
    assert look(20, 996.0, cash=995.0)["reason"] == "active"
    assert look(70, 996.0, cash=995.0)["samples"] == 4
    assert look(75, 997.0, cash=995.0)["samples"] == 5
