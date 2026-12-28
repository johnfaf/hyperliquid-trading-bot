"""The copy of the paper bot's data that an update makes first."""
import sqlite3
import stat
from contextlib import closing
from types import SimpleNamespace

import pytest

from scripts import save_paper_copies as saver
from scripts.paper_storage_capacity import copy_bytes

COMMIT = "a1" * 20


@pytest.fixture
def bot(tmp_path):
    """Its open database, with one trade in the log only, as while it runs."""
    (tmp_path / "paper").mkdir()
    (tmp_path / "saved").mkdir()
    with closing(sqlite3.connect(tmp_path / "paper/bot.db", isolation_level=None)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""CREATE TABLE old_prices (id INTEGER PRIMARY KEY, price BLOB);
                            CREATE TABLE paper_trades (id INTEGER PRIMARY KEY, coin TEXT);
                            CREATE INDEX by_coin ON paper_trades (coin);
                            CREATE TABLE by_name (name TEXT PRIMARY KEY, value TEXT) WITHOUT ROWID;
                            INSERT INTO by_name VALUES ('a', 'b');
                            INSERT INTO paper_trades VALUES (7, 'BTC')""")
        more_prices(db, 200)
        db.execute("INSERT INTO paper_trades VALUES (8, 'ETH')")
        yield db


def more_prices(db, count):
    db.executemany("INSERT INTO old_prices (price) VALUES (?)", [(bytes(20_000),)] * count)
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()


def save(tmp_path, *more):
    """Returns the bot's copy."""
    saver.main([str(tmp_path / "paper"), str(tmp_path / "saved"), COMMIT, "--stock-db", str(tmp_path / "stock.sqlite3"), *more])
    return tmp_path / f"saved/bot-pre-{COMMIT}.db"


def rows(path, table="paper_trades"):
    with closing(sqlite3.connect(path)) as db:
        return db.execute(f"SELECT * FROM {table}").fetchall()


def test_it_saves_everything_while_the_bot_goes_on(bot, tmp_path, capfd):
    for name in ("paper/bot.orders.sqlite3", "stock.sqlite3"):
        with closing(sqlite3.connect(tmp_path / name)) as db, db:
            db.execute(f"CREATE TABLE paper_trades AS SELECT '{name}' AS name")
    copy = save(tmp_path)

    assert rows(copy) == [(7, "BTC"), (8, "ETH")] and len(rows(copy, "old_prices")) == 200
    assert copy.stat().st_size == (tmp_path / "paper/bot.db").stat().st_size and stat.S_IMODE(copy.stat().st_mode) == 0o600
    assert rows(copy.with_name(f"orders-pre-{COMMIT}.db")) == [("paper/bot.orders.sqlite3",)]
    assert rows(copy.with_name(f"stock-pre-{COMMIT}.db")) == [("stock.sqlite3",)]
    assert len(list(copy.parent.iterdir())) == 3
    said, details = capfd.readouterr()
    assert said == " 10% 20% 30% 40% 50% 60% 70% 80% 90%\nChecking that copy, for 5 minutes at most..."
    assert details.splitlines()[0].endswith("by_name paper_trades old_prices")      # The largest comes last


def test_the_room_of_deleted_rows_stays_out_of_the_copy(bot, tmp_path):
    for limit, small in ((90, False), (110, True)):
        bot.execute("DELETE FROM old_prices WHERE id <= ?", (limit,))
        bot.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        (tmp_path / "saved" / f"bot-pre-{COMMIT}.db").unlink(missing_ok=True)
        source, copy = tmp_path / "paper/bot.db", save(tmp_path)
        assert (copy.stat().st_size < source.stat().st_size / 2) == (copy_bytes(source) < source.stat().st_size) == small
        assert abs(copy.stat().st_size - copy_bytes(source)) <= 4 * 4096
        assert rows(copy) == [(7, "BTC"), (8, "ETH")] and len(rows(copy, "old_prices")) == 200 - limit
        assert rows(copy, "by_name") == [("a", "b")]


@pytest.mark.parametrize("deleted", [0, 900])
def test_what_the_bot_writes_meanwhile_is_not_in_the_copy(bot, tmp_path, monkeypatch, deleted):
    """The copy is the state of one moment, and is made only once however much the bot writes."""
    more_prices(bot, 800)       # So that it takes several steps
    bot.execute("DELETE FROM old_prices WHERE id <= ?", (deleted,))
    bot.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    monkeypatch.setattr(saver, "LOOK_AFTER", 50)
    parts = []

    def show(part):
        if len(parts) < 50:
            bot.execute("INSERT INTO paper_trades (coin) VALUES ('SOL')")
        parts.append(part)
    source, copy = tmp_path / "paper/bot.db", tmp_path / "copy"
    saver.save(source, copy, show)
    assert rows(copy) == [(7, "BTC"), (8, "ETH")] and len(rows(copy, "old_prices")) == 1000 - deleted
    assert len(rows(source)) == 2 + min(50, len(parts)) > 4
    assert parts == sorted(parts) and parts[-1] == 1 or deleted


@pytest.mark.parametrize("deleted", [0, 900])
def test_it_stops_before_the_disk_of_the_bot_is_full(bot, tmp_path, monkeypatch, deleted):
    """Until the copy is done, the log of the bot only grows."""
    more_prices(bot, 800)
    bot.execute("DELETE FROM old_prices WHERE id <= ?", (deleted,))
    bot.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    monkeypatch.setattr(saver, "LOOK_AFTER", 50)
    monkeypatch.setattr(saver.shutil, "disk_usage", lambda folder: SimpleNamespace(free=2_000_000))
    monkeypatch.setattr(saver, "tenths", lambda: lambda part: bot.execute("INSERT INTO old_prices VALUES (NULL, ?)", (bytes(300_000),)))
    with pytest.raises(SystemExit, match="half of the free room"):
        save(tmp_path)
    assert 1_000_000 < (tmp_path / "paper/bot.db-wal").stat().st_size < 1_400_000
    assert not list((tmp_path / "saved").iterdir()) and rows(tmp_path / "paper/bot.db") == [(7, "BTC"), (8, "ETH")]


def test_other_faults_show_what_they_are(bot, tmp_path):
    with pytest.raises(sqlite3.OperationalError, match="unable to open database file"):
        saver.save(tmp_path / "paper/bot.db", tmp_path / "no folder/copy")


def test_a_broken_copy_stops_the_update(bot, tmp_path, monkeypatch, capfd):
    whole = saver.save

    def broken(source, target, show):
        whole(source, target, show)
        with closing(sqlite3.connect(target)) as db:
            page = db.execute("SELECT rootpage FROM sqlite_master WHERE name = 'by_coin'").fetchone()[0]
        with target.open("rb+") as file:
            file.seek((page - 1) * 4096)
            file.write(b"\x00" * 100)
    monkeypatch.setattr(saver, "save", broken)
    with pytest.raises(SystemExit, match="failed quick_check"):
        save(tmp_path)
    assert "Broken is paper_trades" in capfd.readouterr().err
    assert [path.suffix for path in (tmp_path / "saved").iterdir()] == [".tmp"]
    with pytest.raises(SystemExit, match="must be inspected first"):
        save(tmp_path)


def test_a_check_that_takes_too_long_ends(bot, tmp_path, monkeypatch, capfd):
    monkeypatch.setattr(saver, "CHECK_S", 0.001)
    copy, seen = save(tmp_path), set()
    assert "took too long" in capfd.readouterr().err

    # Wherever it is stopped, it leaves nothing beside the copy
    monkeypatch.setattr(saver, "print", lambda *words, **where: seen.update(copy.parent.iterdir()), raising=False)
    saver.check(copy)
    assert seen == {copy} and rows(copy) == [(7, "BTC"), (8, "ETH")]


def test_a_copy_that_is_there_stays(bot, tmp_path):
    copy = tmp_path / f"saved/bot-pre-{COMMIT}.db"
    copy.write_bytes(b"saved before")
    assert save(tmp_path).read_bytes() == b"saved before"
