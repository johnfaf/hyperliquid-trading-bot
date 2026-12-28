#!/usr/bin/env python3
"""Authenticate a backup, then optionally test lossless compaction in local scratch."""

from argparse import ArgumentParser
from contextlib import closing
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.recovery_bundle import GIB, LIMIT, REVISION, add_ledger_limit, restore
from src.data.polymarket_snapshot_codec import encode, raw_text

TABLE = "polymarket_market_snapshots"
TRADE_TABLES = ("paper_trades", "paper_account", "decision_snapshots")
MASK = (1 << 256) - 1
BATCH = 512
MAX_IDENTITY_BYTES = 8192


def native_age_identity(contents):
    if len(contents) > MAX_IDENTITY_BYTES:
        raise ValueError("recovery identity input is oversized")
    lines = (line.strip() for line in contents.splitlines())
    keys = [line for line in lines if line and not line.startswith(b"#")]
    if len(keys) != 1 or not re.fullmatch(rb"AGE-SECRET-KEY-1[A-Z0-9]{58}", keys[0]):
        raise ValueError("expected one native age recovery identity on stdin")
    return keys[0] + b"\n"


def json_bytes(value):
    return json.dumps(
        value, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")


def trade_state(db):
    receipts = {}
    for table in TRADE_TABLES:
        digest = sha256()
        count = 0
        for row in db.execute(f"SELECT * FROM {table} ORDER BY rowid"):
            digest.update(json_bytes(row) + b"\n")
            count += 1
        receipts[table] = {"rows": count, "sha256": digest.hexdigest()}
    # Databases created since December 2026 do not have this table.
    stored = db.execute("SELECT 1 FROM sqlite_schema WHERE name = 'polymarket_price_points'").fetchone()
    receipts["price_points"] = db.execute("SELECT count(*) FROM polymarket_price_points").fetchone()[0] if stored else 0
    receipts["schema"] = sha256(
        json_bytes(
            db.execute(
                "SELECT type,name,tbl_name,sql FROM sqlite_schema ORDER BY name"
            ).fetchall()
        )
    ).hexdigest()
    return receipts


def batches(db):
    # Use rowid only as a scan cursor. VACUUM can renumber it on this composite-PK table.
    last = None
    while True:
        args = () if last is None else (last,)
        where = "" if last is None else "WHERE rowid > ?"
        rows = db.execute(
            f"SELECT rowid, * FROM {TABLE} {where} ORDER BY rowid LIMIT {BATCH}",
            args,
        ).fetchall()
        if not rows:
            return
        yield rows
        last = rows[-1][0]


def market_state(db, *, compress=False):
    columns = [row[1] for row in db.execute(f"PRAGMA table_info({TABLE})")]
    if not columns:     # Databases created since December 2026 do not have this table.
        return dict.fromkeys(("rows", "rewritten", "source_payload_bytes", "result_payload_bytes"), 0) | {
            "content_checksum": f"{0:064x}"}
    raw_idx = columns.index("raw_market") + 1
    count = checksum = changed = source_text = result_text = 0
    for rows in batches(db):
        changes = []
        for row in rows:
            text = row[raw_idx]
            original = raw_text(text)
            source_text += len(text.encode("utf-8"))
            h = sha256(json_bytes(row[1:raw_idx] + row[raw_idx + 1 :]))
            h.update(b"\n")
            h.update(original.encode("utf-8"))
            # Include the complete row and its logical key, without depending on physical order.
            checksum = (checksum + int.from_bytes(h.digest(), "big")) & MASK
            packed = encode(original) if compress and text == original else text
            result_text += len(packed.encode("utf-8"))
            if packed != text:
                changes.append((packed, row[0]))
            count += 1
        if changes:
            with db:
                db.executemany(
                    f"UPDATE {TABLE} SET raw_market=? WHERE rowid=?", changes
                )
            changed += len(changes)
    return {
        "rows": count,
        "content_checksum": f"{checksum:064x}",
        "rewritten": changed,
        "source_payload_bytes": source_text,
        "result_payload_bytes": result_text,
    }


def only_payload_update(action, object_name, field_name, *_):
    if action in {sqlite3.SQLITE_INSERT, sqlite3.SQLITE_DELETE, sqlite3.SQLITE_UPDATE}:
        if action != sqlite3.SQLITE_UPDATE or (object_name, field_name) != (
            TABLE,
            "raw_market",
        ):
            return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def compact_verified_restore(root):
    source, result = root / "bot.db", root / "compact-candidate.db"
    original_bytes = source.stat().st_size
    with closing(sqlite3.connect(source.as_uri() + "?mode=rw", uri=True)) as db:
        before = trade_state(db)
        # Faster bulk updates are safe only on this disposable, authenticated restore.
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.set_authorizer(only_payload_update)
        try:
            original = market_state(db, compress=True)
        finally:
            db.set_authorizer(None)
        print(
            f"Re-encoded {original['rewritten']:,} historical snapshots in scratch",
            file=sys.stderr,
            flush=True,
        )
        db.execute("VACUUM INTO ?", (str(result),))
    with closing(sqlite3.connect(result.as_uri() + "?mode=ro", uri=True)) as db:
        if (
            db.execute("PRAGMA quick_check").fetchall() != [("ok",)]
            or trade_state(db) != before
        ):
            raise ValueError(
                "compact candidate did not preserve schema, paper ledger, or price history counts"
            )
        compact = market_state(db)
    for key in ("rows", "content_checksum"):
        if compact[key] != original[key]:
            raise ValueError("compact candidate changed logical snapshot data")
    compressed = result.stat().st_size
    return {
        **original,
        "original_db_bytes": original_bytes,
        "compacted_db_bytes": compressed,
        "savings_bytes": original_bytes - compressed,
        "paper_ledger_unchanged": True,
        "paper_trade_rows": before["paper_trades"]["rows"],
        "price_history_rows": before["price_points"],
    }


def verified_archive(
    archive, age, revision, directory, identity, *, compact=False, byte_limit=LIMIT
):
    with TemporaryDirectory(dir=directory, prefix="fresh-offhost-test-") as tmp:
        root = Path(tmp)
        with subprocess.Popen(
            [str(age), "-d", "-i", "-", str(archive)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as cipher:
            try:
                with cipher.stdin as key:
                    key.write(identity)
                evidence = restore(cipher.stdout, root, revision, byte_limit=byte_limit)
                while cipher.stdout.read(1024 * 1024):
                    pass
                if cipher.wait(timeout=30) != 0:
                    raise ValueError("archive failed authentication")
            finally:
                if cipher.poll() is None:
                    cipher.kill()
                    cipher.wait(timeout=10)
        # Publish restore proof before starting the independent compaction experiment.
        print(json.dumps({"restore": evidence}), flush=True)
        if compact:
            compressed = compact_verified_restore(root)
            print(json.dumps({"compaction": compressed}), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--age", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--compact", action="store_true")
    add_ledger_limit(parser)
    args = parser.parse_args()
    if not REVISION.fullmatch(args.revision):
        parser.error("expected a full deployment SHA")
    scratch = args.scratch.resolve(strict=True)
    with args.archive.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != args.sha256.lower():
            raise ValueError("encrypted archive differs from capture")
    needed = (2 if args.compact else 1) * args.byte_limit + 2 * GIB
    if shutil.disk_usage(scratch).free < needed:
        raise ValueError(
            f"off-host scratch drive needs {needed / GIB:g} GiB free to test restore"
        )
    key = native_age_identity(sys.stdin.buffer.read(MAX_IDENTITY_BYTES + 1))
    verified_archive(
        args.archive.resolve(strict=True),
        args.age.resolve(strict=True),
        args.revision,
        scratch,
        key,
        compact=args.compact,
        byte_limit=args.byte_limit,
    )


if __name__ == "__main__":
    main()
