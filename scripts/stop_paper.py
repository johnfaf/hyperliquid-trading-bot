"""Stop the paper bot for an update, once a checked copy of its trades is on another machine.

Open trades may stay open: the next start fills a stop or target that was reached in between
(src/trading/paper_gap.py).  Every trade that was over in the copy must still be in the bot's database, unchanged.
"""
import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.recovery_bundle import REQUIRED, finished_trades, paper_book


class NoSafeCopy(RuntimeError):
    pass


def _is_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _is_count(value):
    return type(value) is int and value >= 0


def read_receipt(path, *, now=None):
    """The trades of the copy, if it was restored and checked, and is less than a day old."""
    now = now or datetime.now(timezone.utc)
    try:
        with path.open("rb") as handle:
            raw = handle.read(16_385)
        if len(raw) > 16_384:
            raise ValueError("oversized receipt")
        outer = json.loads(raw)
        proof = outer.get("restore", outer)
        snapshot = datetime.fromisoformat(proof["snapshot_at"])
        verified = datetime.fromisoformat(outer.get("verified_at_utc") or outer["verified_at"])
        book = proof["paper_book"]
        over = book.get("finished")
        if (snapshot.tzinfo is None or verified.tzinfo is None or not snapshot <= verified <= now
                or now - snapshot > timedelta(hours=24)
                or proof.get("verified") is not True or not REQUIRED <= set(proof["files"])
                or not _is_hash(outer.get("encrypted_sha256")) or not _is_hash(book["sha256"])
                or not _is_count(book["trades"]) or not _is_count(book["open_trades"])
                or over is not None and not (_is_hash(over["sha256"]) and _is_count(over["last_id"])
                                             and all(map(_is_count, over["open_ids"])))):
            raise ValueError("insufficient receipt")
        return book
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        raise NoSafeCopy("No receipt of a restored and checked copy that is less than a day old.") from None


def compare(database, book):
    """Refuse unless the database still holds every trade that was over in the copy."""
    with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True, timeout=2)) as db:
        over = book.get("finished")
        if over is None:            # An older tool wrote this receipt. It knows the book only as a whole.
            now = paper_book(db) or {}
            same = all(now.get(key) == book[key] for key in ("sha256", "trades", "open_trades"))
        else:
            same = finished_trades(db, over["last_id"], over["open_ids"]) == over
    if not same:
        raise NoSafeCopy("The finished paper trades differ from those of the copy.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--container")
    parser.add_argument("--receipt", type=Path, required=True, help="What the check of the copy on the other machine wrote")
    args = parser.parse_args()
    if args.container is not None and not re.fullmatch(r"[a-f0-9]{64}", args.container):
        parser.error("--container requires an exact Docker container ID")
    try:
        compare(args.database, read_receipt(args.receipt))
        if args.container:
            # It finishes the round it is in, which took up to 63 seconds in tests.
            subprocess.run(["docker", "stop", "-t", "120", args.container], check=True)
    except (NoSafeCopy, sqlite3.Error, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"The paper bot was not stopped: {exc}\n")


if __name__ == "__main__":
    main()
