from contextlib import closing
from datetime import UTC, datetime
from io import BytesIO
import sqlite3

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
        capture_offhost_paper.copy_one([], tmp_path / "not-a-command", "stock.db", original)
    assert original.read_bytes() == b"do not overwrite"


def test_capture_stops_below_the_live_disk_floor(monkeypatch):
    monkeypatch.setattr(
        capture_offhost_paper.subprocess, "check_output", lambda *_a, **_k: b"[3000000000, []]"
    )
    with pytest.raises(ValueError, match="stopped to protect trading writes"):
        capture_offhost_paper.remote_state([])


def test_native_age_identity_accepts_standard_keyfile_comments():
    sample = b"AGE-SECRET-KEY-1" + b"X" * 58
    assert native_age_identity(b"# created by age-keygen\r\n" + sample + b"\r\n") == sample + b"\n"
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
    archive = BytesIO()
    recovery_bundle.pack(tmp_path, rev, archive, captured_after=stamp)
    archive.seek(0)
    assert (
        recovery_bundle.restore(archive, tmp_path, rev)["snapshot_at"]
        == stamp.isoformat()
    )
