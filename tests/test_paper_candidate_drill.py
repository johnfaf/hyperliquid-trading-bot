import json
from contextlib import closing
import sqlite3
from types import SimpleNamespace

import pytest

from scripts.paper_candidate_drill import inspect_candidate, seed


REVISION = "a" * 40
IMAGE = "sha256:" + "b" * 64


def inspect(metadata):
    def run(args, **kwargs):
        assert args == ["docker", "image", "inspect", IMAGE]
        assert kwargs["timeout"] <= 30 and kwargs["check"]
        return SimpleNamespace(stdout=json.dumps([metadata]))
    return run


def metadata():
    return {"Id": IMAGE, "Os": "linux", "Architecture": "amd64", "Size": 1024,
            "Config": {"User": "bot", "Labels": {"org.opencontainers.image.revision": REVISION}}}


def test_candidate_requires_the_nonroot_platform_and_expected_source():
    assert inspect_candidate(IMAGE, REVISION, run=inspect(metadata())) == 1024
    for field, value in (("Architecture", "arm64"), ("Id", "sha256:" + "c" * 64)):
        with pytest.raises(ValueError, match="did not match"):
            inspect_candidate(IMAGE, REVISION, run=inspect({**metadata(), field: value}))
    wrong_user = {**metadata(), "Config": {**metadata()["Config"], "User": "root"}}
    with pytest.raises(ValueError, match="did not match"):
        inspect_candidate(IMAGE, REVISION, run=inspect(wrong_user))


def test_tag_and_wrong_fixture_directory_are_not_accepted(tmp_path):
    with pytest.raises(ValueError, match="full image ID"):
        inspect_candidate("candidate:latest", REVISION, run=inspect(metadata()))
    with pytest.raises(ValueError, match="dedicated /fixture"):
        seed(tmp_path, REVISION)
    assert not list(tmp_path.iterdir())


def test_immutable_snapshot_reader_does_not_create_wal_sidecars(tmp_path):
    from src.ui.v2.desk import read_sqlite

    path = tmp_path / "restored.db"
    with closing(sqlite3.connect(path)) as writer, writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE fixture (label TEXT)")
        writer.execute("INSERT INTO fixture VALUES ('closed')")
    before = set(tmp_path.iterdir())
    with closing(read_sqlite(path, immutable=True)) as reader:
        assert reader.execute("SELECT label FROM fixture").fetchone()[0] == "closed"
        assert set(tmp_path.iterdir()) == before == {path}
