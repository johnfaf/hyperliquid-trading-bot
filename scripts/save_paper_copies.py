"""Save a checked copy of everything that the paper bot has stored, before an update.  The bot goes on meanwhile.

    python3 -I -B scripts/save_paper_copies.py /srv/hyperliquid-bot/paper FOLDER COMMIT

What it prints is for the person who waits.  Which tables it checked goes to stderr.
"""
from argparse import ArgumentParser
from contextlib import closing
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.paper_storage_capacity import copy_bytes  # noqa: E402  -- needs the path above

# On a slow drive the check of a large copy would take hours, so it ends after this time.
CHECK_S = 300
LOOK_AFTER = 100_000    # Steps of SQLite, which is several times a second
LEDGERS = (("bot", "bot.db"), ("decisions", "bot.decisions.sqlite3"), ("orders", "bot.orders.sqlite3"),
           ("risk", "bot.risk.sqlite3"), ("funding", "bot.funding.sqlite3"), ("signals", "bot.signals.sqlite3"),
           ("crash", "bot.crash_buyer.sqlite3"), ("rewards", "bot.polymarket_rewards.sqlite3"),
           ("dips", "bot.index_dip_buyer.sqlite3"), ("coindips", "bot.coin_dip_buyer.sqlite3"),
           ("joint", "bot.joint_account.sqlite3"))


def tenths():
    """Returns what to call with the part that is done.  It prints every tenth once."""
    ahead = [n / 10 for n in range(1, 10)]

    def show(part):
        while ahead and part >= ahead[0]:
            print(f" {ahead.pop(0):.0%}", end="", flush=True)
    return show


def save(source, target, show=lambda part: None):
    """The state of one moment.  Until the copy is done, all that the bot writes stays in the log beside its data."""
    size, log, full = copy_bytes(source), Path(f"{source}-wal"), []
    enough = shutil.disk_usage(source.parent).free / 2

    def step(part):
        show(part)
        if log.exists() and log.stat().st_size > enough:
            full.append(part)
            raise sqlite3.OperationalError("The log is too large")

    try:
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True, isolation_level=None)) as src:
            if size < source.stat().st_size:
                # Most of the file is empty.  This copies only the rows, and builds the rest anew.
                src.set_progress_handler(lambda: step(target.stat().st_size / size) if target.exists() else None, LOOK_AFTER)
                src.execute("VACUUM INTO ?", (str(target),))
            else:
                with closing(sqlite3.connect(target)) as out:
                    src.execute("BEGIN")    # Without this, the copy would start again whenever the bot writes.
                    src.execute("SELECT count(*) FROM sqlite_master").fetchone()
                    src.backup(out, pages=1024, progress=lambda status, left, total: step(1 - left / total), sleep=0.05)
    except sqlite3.OperationalError:
        if not full:
            raise
        target.unlink(missing_ok=True)
        raise SystemExit("The copy was stopped, because the paper bot wrote so much meanwhile that half of the free room on its "
                         "disk was gone.\nIt does that while it deletes old data. Run the update again in a few hours.") from None
    with target.open("rb+") as file:
        os.fsync(file.fileno())


def check(path):
    """One table after the other, the smallest first.  The trades are in small ones, and old prices in the largest."""
    with closing(sqlite3.connect(path.as_uri() + "?immutable=1", uri=True)) as copy:
        def rows(table):
            try:
                return copy.execute(f'SELECT max(rowid) FROM "{table}"').fetchone()[0] or 0
            except sqlite3.OperationalError:    # It has no such number
                return 0
        tables = [name for name, in copy.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        print(f"Sound in {path.name}:", end="", file=sys.stderr)
        for table in sorted(tables, key=rows):
            faults = copy.execute(f'PRAGMA quick_check("{table}")').fetchall()
            if faults != [("ok",)]:
                raise SystemExit(f"\nBroken is {table}: {faults[0][0]}")
            print(f" {table}", end="", file=sys.stderr, flush=True)
        print(file=sys.stderr)


def main(words=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("commit", nargs="?")
    parser.add_argument("--stock-db", type=Path, default=Path("/var/lib/hyperliquid-stock-paper/orders.sqlite3"))
    parser.add_argument("--check", action="store_true", help="Only check this copy")
    args = parser.parse_args(words)
    if args.check:
        check(args.data)
        return
    for kind, name in (*LEDGERS, ("stock", args.stock_db)):
        source, copy = args.data / name, args.folder / f"{kind}-pre-{args.commit}.db"
        if copy.exists() or (kind != "bot" and not source.exists()):
            continue
        unchecked = copy.with_suffix(".tmp")
        if unchecked.exists():
            raise SystemExit("previous incomplete backup must be inspected first")
        save(source, unchecked, tenths() if kind == "bot" else lambda part: None)
        if kind == "bot":
            print(f"\nChecking that copy, for {CHECK_S // 60} minutes at most...", end="", flush=True)
        try:
            # A process of its own, because older versions of SQLite do not let one stop in the middle of a table.
            subprocess.run([sys.executable, "-I", "-B", __file__, "--check", unchecked], check=True, timeout=CHECK_S)
        except subprocess.TimeoutExpired:
            print("\nThe other tables were not checked, because that took too long", file=sys.stderr, flush=True)
        except subprocess.CalledProcessError:
            raise SystemExit("pre-rollout SQLite backup failed quick_check") from None
        unchecked.chmod(0o600)
        unchecked.replace(copy)


if __name__ == "__main__":
    main()
