"""Refuse to stop a SQLite-authoritative paper worker with any open trade."""
import argparse
from contextlib import closing
from pathlib import Path
import re
import sqlite3
import subprocess


class OpenPaperBook(RuntimeError):
    pass


def stop_if_flat(database, stop=None):
    mode = "ro" if stop is None else "rw"
    with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode={mode}", uri=True, timeout=2)) as db:
        if stop is not None:
            # Admission uses BEGIN IMMEDIATE too. Hold the writer lock until the worker exits.
            db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM paper_trades WHERE status = 'open' LIMIT 1").fetchone():
            raise OpenPaperBook("Crypto paper book still has an open trade; rollout blocked.")
        if stop is not None:
            stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--container")
    args = parser.parse_args()
    if args.container is not None and not re.fullmatch(r"[a-f0-9]{64}", args.container):
        parser.error("--container requires an exact Docker container ID")

    def stop():
        subprocess.run(["docker", "stop", "--time", "60", args.container], check=True)

    try:
        stop_if_flat(args.database, None if args.check_only else stop)
    except (OpenPaperBook, sqlite3.Error, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Cannot confirm a flat crypto shutdown: {exc}\n")


if __name__ == "__main__":
    main()
