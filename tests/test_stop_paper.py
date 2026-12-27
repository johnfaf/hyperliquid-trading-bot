"""An update may stop the paper bot with open trades, if a checked copy holds every finished one."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import sqlite3
import sys

import pytest

import config
from scripts import stop_paper
from scripts.recovery_bundle import REQUIRED, paper_book
from src.data import database as bot

NOW = datetime.now(timezone.utc)


@pytest.fixture
def database(tmp_path, monkeypatch):
    path = tmp_path / "bot test.db"
    monkeypatch.setattr(config, "DB_PATH", str(path))
    bot.init_db()
    bot.init_paper_account(1000)
    change(path, "INSERT INTO paper_trades (id, coin, side, status, entry_price, exit_price, size, leverage, pnl, opened_at, closed_at) "
                 "VALUES (1, 'BTC', 'long', 'closed', 100, 103, 1, 1, 3, '2026-05-01T00:00:00Z', '2026-05-01T01:00:00Z')")
    trade(path, 2, "ETH")
    return path


def change(database, statement):
    with closing(sqlite3.connect(database)) as db, db:
        db.execute(statement)


def trade(database, number, coin):
    change(database, "INSERT INTO paper_trades (id, coin, side, status, entry_price, size, leverage, opened_at) "
                     f"VALUES ({number}, '{coin}', 'short', 'open', 50, 1, 1, '2026-05-01T00:00:00Z')")


def receipt(database, hours_ago=1.0, whole=False, **changes):
    with closing(sqlite3.connect(database)) as db:
        proof = {"verified": True, "files": sorted(REQUIRED), "snapshot_at": (NOW - timedelta(hours=hours_ago)).isoformat(),
                 "paper_book": paper_book(db), **changes}
    path = database.with_suffix(".json")
    checked = {**proof, "verified_at": NOW.isoformat()} if whole else {"restore": proof, "verified_at_utc": NOW.isoformat()}
    path.write_text(json.dumps({**checked, "encrypted_sha256": "a" * 64}))
    return path


def run(monkeypatch, database, copy, *mode):
    stopped = []
    monkeypatch.setattr(stop_paper.subprocess, "run", lambda command, check: stopped.append(command))
    monkeypatch.setattr(sys, "argv", ["stop_paper", str(database), "--receipt", str(copy), *(mode or ("--container", "b" * 64))])
    try:
        stop_paper.main()
    except SystemExit as stop:
        assert stop.code == 1 and stopped == []
        return False
    return stopped or True


@pytest.mark.parametrize("whole", (True, False))       # The two forms in which the tools write a receipt
def test_trades_may_open_and_close_after_the_copy(monkeypatch, database, whole):
    copy = receipt(database, whole=whole)
    change(database, "UPDATE paper_trades SET status = 'closed', exit_price = 49, pnl = 1 WHERE id = 2")
    change(database, "UPDATE paper_account SET balance = 1001")
    trade(database, 3, "SOL")
    assert run(monkeypatch, database, copy, "--check-only") is True
    assert run(monkeypatch, database, copy) == [["docker", "stop", "--time", "60", "b" * 64]]


@pytest.mark.parametrize("damage", ("UPDATE paper_trades SET pnl = 30 WHERE id = 1", "DELETE FROM paper_trades WHERE id = 1"))
def test_a_finished_trade_that_is_missing_or_changed_stops_the_update(monkeypatch, database, damage):
    copy = receipt(database)
    change(database, damage)
    assert not run(monkeypatch, database, copy)


@pytest.mark.parametrize("wrong", (
    {"hours_ago": 25}, {"verified": False}, {"files": ["bot.db"]}, {"paper_book": None},
    {"paper_book": {"sha256": "c" * 64, "trades": 1, "open_trades": 0, "finished": {"sha256": "c" * 64, "last_id": "1", "open_ids": []}}},
))
def test_an_old_or_incomplete_receipt_stops_the_update(monkeypatch, database, wrong):
    assert not run(monkeypatch, database, receipt(database, **wrong))


def test_the_receipt_of_an_older_tool_still_needs_the_very_same_trades(monkeypatch, database):
    with closing(sqlite3.connect(database)) as db:
        book = paper_book(db)
    del book["finished"]
    copy = receipt(database, paper_book=book)
    assert run(monkeypatch, database, copy)
    change(database, "UPDATE paper_trades SET status = 'closed', exit_price = 49, pnl = 1 WHERE id = 2")
    assert not run(monkeypatch, database, copy)


def test_a_missing_database_is_not_created(monkeypatch, tmp_path, database):
    absent = tmp_path / "absent.db"
    assert not run(monkeypatch, absent, receipt(database)) and not absent.exists()
