"""Old rows leave the database a few at a time."""
from datetime import datetime, timedelta, timezone
import sqlite3

import pytest

import config
from src.data import database as db
from src.data import housekeeping
from src.trading.equity_risk import EquityRiskLedger

NOW = datetime(2026, 12, 26, 12, tzinfo=timezone.utc)


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = tmp_path / "bot.db"
    monkeypatch.setattr(config, "DB_PATH", str(path))
    monkeypatch.setattr(db, "_DB_PATH", str(path))
    monkeypatch.setattr(config, "POLYMARKET_HISTORY_RETENTION_DAYS", 1)
    monkeypatch.setattr(housekeeping.clock_provider, "utc_now", lambda: NOW)
    db.init_db()
    with sqlite3.connect(path) as conn:
        # As databases of older versions have it.
        conn.execute("CREATE TABLE polymarket_market_snapshots (market_id TEXT, observed_at_ms INTEGER, raw_market TEXT)")
        conn.execute("INSERT INTO strategies (id, name, description, strategy_type, discovered_at) VALUES (1, 'a', '', 'swing', 'x')")
    return path


def fill(path, hours, rows=1):
    """So many rows of that age in every table."""
    at = NOW - timedelta(hours=hours)
    with sqlite3.connect(path) as conn:
        for n in range(rows):
            stamp = at + timedelta(milliseconds=n)
            ms = int(stamp.timestamp() * 1000)
            conn.execute("INSERT INTO polymarket_price_points (token_id, timestamp_ms, price) VALUES ('a', ?, 0.5)", (ms,))
            conn.execute("INSERT INTO polymarket_market_snapshots VALUES ('a', ?, '{}')", (ms,))
            conn.execute("INSERT INTO data_source_health_history (observed_at, source_name, status) VALUES (?, 'a', 'UP')",
                         (stamp.isoformat(),))
            conn.execute("INSERT INTO strategy_scores (strategy_id, timestamp, score) VALUES (1, ?, 0.5)", (stamp.isoformat(),))
            conn.execute("""INSERT INTO position_snapshots (trader_address, timestamp, coin, side, size, entry_price)
                            VALUES ('0xa', ?, 'BTC', 'long', 1, 1)""", (stamp.isoformat(),))


def left(path):
    with sqlite3.connect(path) as conn:
        return [conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in (
            "polymarket_price_points", "polymarket_market_snapshots", "data_source_health_history", "strategy_scores", "position_snapshots")]


def test_only_rows_older_than_their_limit_go(store):
    for hours in (24 * 31, 24 * 3, 36, 23, 0):
        fill(store, hours)

    assert housekeeping.tidy() == {"data_source_health_history": 2, "strategy_scores": 1, "position_snapshots": 1,
                                   "polymarket_price_points": 3, "polymarket_market_snapshots": 3}
    assert left(store) == [2, 2, 3, 4, 4]
    assert set(housekeeping.tidy().values()) == {0} and left(store) == [2, 2, 3, 4, 4]


def test_a_large_backlog_goes_in_steps(store, monkeypatch):
    fill(store, 24 * 40, rows=25)
    fill(store, 1, rows=5)
    monkeypatch.setattr(housekeeping, "STEP_ROWS", 10)

    assert housekeeping._delete_some("polymarket_price_points", "timestamp_ms", "timestamp_ms", int(NOW.timestamp() * 1000)) == 10
    monkeypatch.setattr(housekeeping, "WORK_S", 0)      # No time left
    assert housekeeping.tidy() == {} and left(store) == [20, 30, 30, 30, 30]
    monkeypatch.setattr(housekeeping, "WORK_S", 10)
    housekeeping.tidy()
    assert left(store) == [5, 5, 5, 5, 5]


def test_zero_days_keeps_every_price(store, monkeypatch):
    fill(store, 24 * 400)
    monkeypatch.setattr(config, "POLYMARKET_HISTORY_RETENTION_DAYS", 0)
    housekeeping.tidy()
    assert left(store) == [1, 1, 0, 0, 0]


def test_one_broken_table_does_not_stop_the_others(store, monkeypatch, caplog):
    fill(store, 24 * 40)
    with sqlite3.connect(store) as conn:
        conn.execute("ALTER TABLE data_source_health_history RENAME COLUMN observed_at TO seen_at")
    assert housekeeping.tidy() == {"strategy_scores": 1, "position_snapshots": 1, "polymarket_price_points": 1, "polymarket_market_snapshots": 1}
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
