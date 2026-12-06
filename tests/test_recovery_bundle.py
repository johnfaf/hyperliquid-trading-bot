from contextlib import closing
from io import BytesIO
import sqlite3

import pytest

from scripts import capture_offhost_paper, recovery_bundle
from src.learning.promotion_review import review


def test_recovery_bundle_round_trip_and_required_ledgers(tmp_path):
    revision = "a"*40
    scratch = tmp_path/"scratch"
    scratch.mkdir()
    for name in recovery_bundle.REQUIRED:
        file = tmp_path/f"{name[:-3]}-pre-{revision}.db"
        with closing(sqlite3.connect(file)) as conn, conn:
            for table in recovery_bundle.LEDGERS[name]:
                conn.execute(f"CREATE TABLE {table} (id INTEGER PRIMARY KEY)")
    archive = BytesIO()
    recovery_bundle.pack(tmp_path, revision, archive)
    assert recovery_bundle.latest(tmp_path)["revision"] == revision
    restored = recovery_bundle.restore(BytesIO(archive.getvalue()), scratch, revision)
    assert restored["verified"] is True
    assert set(restored["files"]) == recovery_bundle.REQUIRED
    assert restored["snapshot_at"] is not None
    wrong = tmp_path/"wrong-revision"
    wrong.mkdir()
    with pytest.raises(ValueError, match="manifest"):
        recovery_bundle.restore(BytesIO(archive.getvalue()), wrong, "b"*40)


def test_crypto_only_capture_can_be_selected_and_verified(tmp_path):
    revision = "b" * 40
    capture_id = f"crypto-pre-{revision}.A1B2C3D4"
    source = tmp_path / capture_id
    source.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    for name in recovery_bundle.REQUIRED:
        with closing(sqlite3.connect(source / f"{name[:-3]}-pre-{revision}.db")) as conn, conn:
            for table in recovery_bundle.LEDGERS[name]:
                conn.execute(f"CREATE TABLE {table} (id INTEGER PRIMARY KEY)")
    state = recovery_bundle.latest(tmp_path)
    assert state["capture_id"] == capture_id
    archive = BytesIO()
    recovery_bundle.pack(tmp_path, revision, archive, capture_id=capture_id)
    restored = recovery_bundle.restore(BytesIO(archive.getvalue()), scratch, revision, capture_id=capture_id)
    assert restored["snapshot_at"] == state["snapshot_at"]
    assert restored["capture_id"] == capture_id


def test_live_capture_capacity_accounts_for_both_receive_copies(tmp_path, monkeypatch):
    from types import SimpleNamespace

    present = {name: 2*recovery_bundle.GIB for name in recovery_bundle.REQUIRED}
    needed = 2*sum(present.values()) + capture_offhost_paper.MIN_LOCAL_FREE + capture_offhost_paper.ARCHIVE_OVERHEAD
    monkeypatch.setattr(capture_offhost_paper.shutil, "disk_usage", lambda _: SimpleNamespace(free=needed-1))
    plan = capture_offhost_paper.capture_space(tmp_path, present)
    assert not plan["ready"] and plan["local_shortfall_bytes"] == 1
    assert plan["local_required_bytes"] == needed
    with pytest.raises(ValueError, match="missing"):
        capture_offhost_paper.capture_space(tmp_path, {})


def test_restore_checks_scratch_reserve_before_writing(tmp_path, monkeypatch):
    from types import SimpleNamespace

    revision = "c"*40
    for name in recovery_bundle.REQUIRED:
        with closing(sqlite3.connect(tmp_path/f"{name[:-3]}-pre-{revision}.db")) as conn, conn:
            for table in recovery_bundle.LEDGERS[name]:
                conn.execute(f"CREATE TABLE {table} (id INTEGER PRIMARY KEY)")
    archive = BytesIO()
    recovery_bundle.pack(tmp_path, revision, archive)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(recovery_bundle.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(ValueError, match="disk reserve"):
        recovery_bundle.restore(BytesIO(archive.getvalue()), scratch, revision)
    assert not list(scratch.iterdir())


def test_release_review_never_grants_live_permission():
    outcome = {"closed": 35, "net": 55., "net_without_largest": 35., "cash": 0.}
    host = {"forward_shadow": {"state": "Window complete", "stale": False, "results": {"base": outcome, "stress": outcome}}}
    evidence = {"available": True, "rows": [{"state": "Ready for human review"}]}
    report = {row["check"]: row["result"] for row in review(evidence, host)}
    assert report["Frozen BTC study"] == "Passed evidence screen only"
    assert report["Off-host recovery"] == "No verified snapshot"
    assert report["Live release approval"] == "Locked"
    outcome["closed"] = 0
    assert review(evidence, host)[1]["result"] == "Too few completed trades"
