import gzip
from hashlib import sha256
import os

import pytest

from scripts import archive_sqlite_rollback as backups


def test_archive_replaces_only_the_verified_immutable_file(tmp_path, monkeypatch):
    monkeypatch.setattr(backups, "_sync_dir", lambda _: None)
    source = tmp_path / ("bot-pre-" + "a"*40 + ".db")
    data = b"immutable backup"*10_000
    source.write_bytes(data)
    summary = backups.archive(tmp_path, source.name)
    assert not source.exists() and summary["bytes_saved"] > 0
    assert sha256(data).hexdigest() == summary["sha256_uncompressed"]
    assert gzip.decompress((tmp_path/summary["archive"]).read_bytes()) == data


def test_archive_rejects_live_names_and_sqlite_sidecars(tmp_path):
    name = "bot-pre-" + "b"*40 + ".db"
    (tmp_path/name).write_bytes(b"backup")
    (tmp_path/(name + "-wal")).touch()
    with pytest.raises(ValueError, match="sidecars"):
        backups.archive(tmp_path, name)
    with pytest.raises(ValueError, match="exact rollout backup filename"):
        backups.archive(tmp_path, "bot.db")
    assert (tmp_path/name).read_bytes() == b"backup"


def test_copies_of_earlier_updates_make_room_the_oldest_first(tmp_path):
    copies = ["bot-pre-{}.db", "crypto-pre-b/bot-pre-{}.db", "crypto-pre-b/signals-pre-{}.db", "crypto-pre-c/bot-pre-{}.db"]
    for age, name in enumerate(copies):
        copies[age] = tmp_path / name.format("abbc"[age] * 40)
        copies[age].parent.mkdir(exist_ok=True)
        copies[age].write_bytes(bytes(10_000))
        os.utime(copies[age], (1e9 + age, 1e9 + age))
    (tmp_path / "study.db").write_bytes(b"not from an update")
    copies[1].with_name(copies[1].name + "-journal").write_bytes(b"open")      # Somebody works with that one

    rooms = iter([False, False, False, True])
    done = list(backups.make_room(tmp_path, lambda: next(rooms)))
    assert [row.get("archive") or row["kept"] for row in done] == [copies[0].name + ".gz", copies[1].name, copies[2].name + ".gz"]
    assert "sidecars" in done[1]["because"]
    assert [path.exists() for path in copies] == [False, True, False, True]

    list(backups.make_room(tmp_path, lambda: False))
    assert [path.exists() for path in copies] == [False, True, False, False]
    assert (tmp_path / "study.db").exists()
