from argparse import ArgumentParser
from contextlib import closing
from datetime import UTC, datetime
from io import BytesIO
import json
import sqlite3
from types import SimpleNamespace

import pytest

from scripts import recovery_bundle
from scripts import capture_offhost_paper
from scripts.verify_offhost_paper import compact_verified_restore, native_age_identity
from src.data.polymarket_snapshot_codec import raw_text


def test_compaction_preserves_raw_payload_bytes_and_trade_history(tmp_path):
    raw = '{"description":"' + chr(233) * 240 + '", "keys":[2, 1]}'
    with closing(sqlite3.connect(tmp_path / "bot.db")) as db, db:
        db.executescript("""
            CREATE TABLE paper_account(id INTEGER PRIMARY KEY, balance REAL);
            CREATE TABLE paper_trades(id INTEGER PRIMARY KEY, metadata TEXT);
            CREATE TABLE decision_snapshots(decision_id TEXT PRIMARY KEY, status TEXT);
            CREATE TABLE polymarket_price_points(source TEXT);
            CREATE TABLE polymarket_market_snapshots(
                market_id TEXT, observed_at_ms INTEGER, raw_market TEXT,
                PRIMARY KEY(market_id, observed_at_ms)
            );
            INSERT INTO paper_account VALUES(1, 1000);
            INSERT INTO paper_trades VALUES(1, '{"decision":"filled"}');
            INSERT INTO decision_snapshots VALUES('a', 'filled');
            INSERT INTO polymarket_price_points VALUES('a');
        """)
        db.executemany(
            "INSERT INTO polymarket_market_snapshots VALUES(?,?,?)",
            [("a", 1, raw), ("b", 2, "{}")],
        )
    result = compact_verified_restore(tmp_path)
    assert result["rewritten"] == 1 and result["rows"] == 2
    assert result["paper_ledger_unchanged"] and result["price_history_rows"] == 1
    with closing(sqlite3.connect(tmp_path / "compact-candidate.db")) as db:
        assert db.execute("SELECT balance FROM paper_account").fetchone() == (1000,)
        (packed,) = db.execute(
            "SELECT raw_market FROM polymarket_market_snapshots WHERE market_id='a'"
        ).fetchone()
        assert packed != raw and raw_text(packed) == raw


def test_a_database_that_never_had_the_questions_is_checked_too(tmp_path):
    with closing(sqlite3.connect(tmp_path / "bot.db")) as db, db:
        db.executescript("""
            CREATE TABLE paper_account(id, balance);
            CREATE TABLE paper_trades(id);
            CREATE TABLE decision_snapshots(id);
            INSERT INTO paper_trades VALUES(1);
        """)
    result = compact_verified_restore(tmp_path)
    assert (result["rows"], result["price_history_rows"], result["paper_trade_rows"]) == (0, 0, 1)


def test_compaction_refuses_a_trigger_that_changes_the_paper_ledger(tmp_path):
    with closing(sqlite3.connect(tmp_path / "bot.db")) as db, db:
        db.executescript("""
            CREATE TABLE paper_account(id, balance);
            CREATE TABLE paper_trades(id);
            CREATE TABLE decision_snapshots(id);
            CREATE TABLE polymarket_price_points(id);
            CREATE TABLE polymarket_market_snapshots(raw_market);
            INSERT INTO paper_account VALUES(1, 1000);
            CREATE TRIGGER corrupt AFTER UPDATE ON polymarket_market_snapshots
            BEGIN UPDATE paper_account SET balance=0; END;
        """)
        db.execute(
            "INSERT INTO polymarket_market_snapshots VALUES(?)",
            ('{"s":"' + "x" * 2000 + '"}',),
        )
    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        compact_verified_restore(tmp_path)
    assert not (tmp_path / "compact-candidate.db").exists()
    with closing(sqlite3.connect(tmp_path / "bot.db")) as db:
        assert db.execute("SELECT balance FROM paper_account").fetchone() == (1000,)


def test_capture_does_not_overwrite_existing_replica(tmp_path):
    original = tmp_path / "stock.db"
    original.write_bytes(b"do not overwrite")
    with pytest.raises(FileExistsError):
        capture_offhost_paper.copy_one(
            [], tmp_path / "not-a-command", "stock.db", original
        )
    assert original.read_bytes() == b"do not overwrite"


def test_capture_stops_below_the_live_disk_floor(monkeypatch):
    monkeypatch.setattr(
        capture_offhost_paper.subprocess,
        "check_output",
        lambda *_a, **_k: b"[3000000000, []]",
    )
    with pytest.raises(ValueError, match="stopped to protect trading writes"):
        capture_offhost_paper.remote_state([])


def test_larger_capture_requires_an_explicit_limit_and_still_checks_local_space(
    monkeypatch, tmp_path
):
    gib = recovery_bundle.GIB
    source = capture_offhost_paper.ORIGINS["bot.db"]
    response = json.dumps([6 * gib, {source: 22 * gib}]).encode()
    monkeypatch.setattr(
        capture_offhost_paper.subprocess, "check_output", lambda *_a, **_k: response
    )
    parser = ArgumentParser()
    recovery_bundle.add_ledger_limit(parser)
    with pytest.raises(ValueError, match="source ledgers plus WAL"):
        capture_offhost_paper.remote_state(
            [], byte_limit=parser.parse_args([]).byte_limit
        )
    larger = parser.parse_args(["--max-ledger-gib", "24"]).byte_limit
    assert capture_offhost_paper.remote_state([], byte_limit=larger) == {
        "bot.db": 22 * gib
    }
    assert capture_offhost_paper.transfer_budget(22 * gib) > 15 * 60
    with pytest.raises(SystemExit):
        parser.parse_args(["--max-ledger-gib", "65"])
    monkeypatch.setattr(
        capture_offhost_paper.shutil, "disk_usage", lambda _: SimpleNamespace(free=gib)
    )
    with pytest.raises(ValueError, match="2.00 GiB"):
        capture_offhost_paper.require_local_space(tmp_path, 2 * gib, "transfer reserve")


def test_native_age_identity_accepts_standard_keyfile_comments():
    sample = b"AGE-SECRET-KEY-1" + b"X" * 58
    assert (
        native_age_identity(b"# created by age-keygen\r\n" + sample + b"\r\n")
        == sample + b"\n"
    )
    with pytest.raises(ValueError, match="one native"):
        native_age_identity(sample + b"\n" + sample)


def test_explicit_capture_timestamp_survives_verified_restore(tmp_path):
    rev = "1" * 40
    stamp = datetime(2026, 12, 4, 10, tzinfo=UTC)
    for label in recovery_bundle.REQUIRED:
        with (
            closing(sqlite3.connect(tmp_path / f"{label[:-3]}-pre-{rev}.db")) as db,
            db,
        ):
            for name in recovery_bundle.LEDGERS[label]:
                db.execute(f"CREATE TABLE {name}(id)")
    raw_size = sum(path.stat().st_size for path in tmp_path.glob("*.db"))
    with pytest.raises(ValueError, match="configured restore size limit"):
        recovery_bundle.pack(tmp_path, rev, BytesIO(), byte_limit=raw_size - 1)
    archive = BytesIO()
    recovery_bundle.pack(
        tmp_path, rev, archive, captured_after=stamp, byte_limit=raw_size
    )
    undersized = tmp_path / "undersized"
    undersized.mkdir()
    with pytest.raises(ValueError, match="oversized ledger"):
        recovery_bundle.restore(
            BytesIO(archive.getvalue()), undersized, rev, byte_limit=raw_size - 1
        )
    archive.seek(0)
    assert (
        recovery_bundle.restore(archive, tmp_path, rev, byte_limit=raw_size)[
            "snapshot_at"
        ]
        == stamp.isoformat()
    )
