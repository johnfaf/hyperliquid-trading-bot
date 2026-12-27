"""Refuse to stop a SQLite-authoritative paper worker with any open trade."""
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
from scripts.recovery_bundle import REQUIRED, paper_book


class OpenPaperBook(RuntimeError):
    pass


def read_receipt(path, *, now=None):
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
        book = proof.get("paper_book") or {}
        if (snapshot.tzinfo is None or verified.tzinfo is None or not snapshot <= verified <= now
                or now - snapshot > timedelta(hours=24)
                or proof.get("verified") is not True or not REQUIRED <= set(proof["files"])
                or not re.fullmatch(r"[a-f0-9]{64}", outer.get("encrypted_sha256", ""))
                or not re.fullmatch(r"[a-f0-9]{64}", book.get("sha256", ""))
                or type(book.get("trades")) is not int or book["trades"] < 0
                or type(book.get("open_trades")) is not int or book["open_trades"] != 0):
            raise ValueError("insufficient receipt")
        return book
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        raise OpenPaperBook("No recent verified off-host receipt for a flat paper book.") from None


def stop_if_flat(database, stop=None, *, expected_book=None):
    mode = "ro" if stop is None else "rw"
    with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode={mode}", uri=True, timeout=2)) as db:
        if stop is not None:
            # Admission uses BEGIN IMMEDIATE too. Hold the writer lock until the worker exits.
            db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM paper_trades WHERE status = 'open' LIMIT 1").fetchone():
            raise OpenPaperBook("Crypto paper book still has an open trade; rollout blocked.")
        if expected_book is not None and expected_book != paper_book(db):
            raise OpenPaperBook("The current paper book differs from the independently restored copy.")
        if stop is not None:
            stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--container")
    parser.add_argument("--receipt", type=Path, help="Fresh receipt required for stopping a worker")
    args = parser.parse_args()
    if args.container is not None and not re.fullmatch(r"[a-f0-9]{64}", args.container):
        parser.error("--container requires an exact Docker container ID")
    if args.container and args.receipt is None:
        parser.error("--container requires a verified --receipt")

    def stop():
        subprocess.run(["docker", "stop", "--time", "60", args.container], check=True)

    try:
        book = read_receipt(args.receipt) if args.receipt else None
        stop_if_flat(args.database, None if args.check_only else stop, expected_book=book)
    except (OpenPaperBook, sqlite3.Error, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Cannot confirm a flat crypto shutdown: {exc}\n")


if __name__ == "__main__":
    main()
