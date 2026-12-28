"""Gives the empty room in the bot's database file back to the disk.

SQLite keeps the room of deleted rows inside the file and fills it again later.  After many rows were deleted at once,
for example by ``src/data/housekeeping.py`` on a database that had grown for months, this makes the file small.

It writes a second copy of the data beside the database for a moment, so it needs up to twice the size of what is left
on that disk, and refuses to start without it.  Nothing else can write until it is done, which takes seconds to a few
minutes.  Best run it while the bot is stopped; while it runs, the bot may report "database is locked" for a while.

    python -m scripts.vacuum_runtime_db --dry-run    # How much it would give back
    python -m scripts.vacuum_runtime_db
"""
from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import sys
import time
from pathlib import Path

# Make ``src`` importable when the script is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402  -- needs sys.path mutation first


def _db_file_size_bytes(db_path: str) -> int:
    """Return the size in bytes of the SQLite DB file, 0 if missing."""
    try:
        return os.path.getsize(db_path)
    except OSError:
        return 0


def _human_bytes(n: int) -> str:
    """Format a byte count as a human-readable string."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} PB"


def inspect_db(db_path: str) -> dict:
    """Return a snapshot of useful PRAGMA counters before/after VACUUM.

    Used in both --dry-run mode (just inspection) and as the before/
    after snapshot for the real VACUUM run.
    """
    snapshot = {
        "db_path": db_path,
        "file_size_bytes": _db_file_size_bytes(db_path),
        "page_count": 0,
        "page_size": 0,
        "freelist_count": 0,
    }
    try:
        # Open with a short busy_timeout for the inspection -- if we
        # can't even read PRAGMAs because of a writer, defer.
        conn = sqlite3.connect(db_path, timeout=5.0)
        try:
            for pragma in ("page_count", "page_size", "freelist_count"):
                row = conn.execute(f"PRAGMA {pragma}").fetchone()
                snapshot[pragma] = int(row[0]) if row and row[0] is not None else 0
        finally:
            conn.close()
    except sqlite3.OperationalError as exc:
        snapshot["error"] = str(exc)
    return snapshot


def run_vacuum(db_path: str, busy_timeout_ms: int = 30_000) -> dict:
    """Execute ``VACUUM`` on the given DB file.

    Returns a dict with before/after snapshots, elapsed seconds, and
    an ``error`` key when something went wrong.
    """
    before = inspect_db(db_path)
    if "error" in before:
        return {"before": before, "after": before, "elapsed_s": 0.0,
                "error": f"Pre-VACUUM inspection failed: {before['error']}"}

    folder = os.path.dirname(os.path.abspath(db_path))
    needed = 2 * (before["page_count"] - before["freelist_count"]) * before["page_size"]
    if shutil.disk_usage(folder).free < needed:
        return {"before": before, "after": before, "elapsed_s": 0.0,
                "error": f"it needs {_human_bytes(needed)} free on the disk of {folder}"}
    os.environ["SQLITE_TMPDIR"] = folder    # Without this the second copy goes into the container's own small disk.

    result: dict = {"before": before}
    started = time.time()
    try:
        # Open with a longer busy_timeout so we wait for live writers
        # to release their locks rather than failing on the first
        # contention.  ``isolation_level=None`` puts us in autocommit
        # mode, which is required for VACUUM (it can't run inside a
        # transaction).
        conn = sqlite3.connect(
            db_path,
            timeout=busy_timeout_ms / 1000.0,
            isolation_level=None,
        )
        try:
            conn.execute(f"PRAGMA busy_timeout = {int(busy_timeout_ms)}")
            conn.execute("VACUUM")
        finally:
            conn.close()
    except sqlite3.OperationalError as exc:
        result["elapsed_s"] = round(time.time() - started, 2)
        result["after"] = inspect_db(db_path)
        result["error"] = str(exc)
        return result

    result["elapsed_s"] = round(time.time() - started, 2)
    result["after"] = inspect_db(db_path)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Report freelist + file size, do not VACUUM",
    )
    parser.add_argument(
        "--db-path", type=str, default=None,
        help="Override DB path (default: config.DB_PATH or /data/bot.db)",
    )
    parser.add_argument(
        "--busy-timeout-ms", type=int, default=30_000,
        help="Wait up to N ms for the EXCLUSIVE lock (default 30000 = 30s)",
    )
    args = parser.parse_args()

    db_path = args.db_path or getattr(config, "DB_PATH", "/data/bot.db")
    print(f"Target DB: {db_path}")

    snapshot = inspect_db(db_path)
    if "error" in snapshot:
        print(f"ERROR: cannot inspect DB: {snapshot['error']}", file=sys.stderr)
        return 2

    page_size = snapshot["page_size"] or 0
    page_count = snapshot["page_count"] or 0
    freelist = snapshot["freelist_count"] or 0
    live_pages = max(0, page_count - freelist)
    reclaim_estimate = freelist * page_size
    on_disk = snapshot["file_size_bytes"]

    print(f"  on-disk size:    {_human_bytes(on_disk)} ({on_disk:,} bytes)")
    print(f"  page size:       {page_size:,} bytes")
    print(f"  total pages:     {page_count:,}")
    print(f"  live pages:      {live_pages:,}")
    print(f"  freelist pages:  {freelist:,}  ({100 * freelist / max(page_count, 1):.1f}%)")
    print(f"  reclaim est.:    {_human_bytes(reclaim_estimate)} ({reclaim_estimate:,} bytes)")
    print()

    if args.dry_run:
        print("Dry-run: VACUUM would reclaim the freelist pages above. "
              "Re-run without --dry-run to apply.")
        return 0

    if freelist == 0:
        print("No freelist pages to reclaim -- VACUUM would only rewrite "
              "live pages.  Exiting without VACUUM.")
        return 0

    print(f"Running VACUUM (busy_timeout={args.busy_timeout_ms} ms) ...")
    result = run_vacuum(db_path, busy_timeout_ms=args.busy_timeout_ms)

    after = result.get("after", {})
    elapsed = result.get("elapsed_s", 0.0)
    if "error" in result:
        print(f"VACUUM FAILED after {elapsed}s: {result['error']}",
              file=sys.stderr)
        return 3

    after_size = after.get("file_size_bytes", 0)
    reclaimed = on_disk - after_size
    print()
    print(f"VACUUM complete in {elapsed}s")
    print(f"  before:  {_human_bytes(on_disk)} ({on_disk:,} bytes)")
    print(f"  after:   {_human_bytes(after_size)} ({after_size:,} bytes)")
    print(f"  reclaimed: {_human_bytes(reclaimed)} ({reclaimed:,} bytes)")
    print(f"  pages:   {page_count:,} -> {after.get('page_count', 0):,}")
    print(f"  freelist now: {after.get('freelist_count', 0):,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
