"""Small, restorable BTC evidence bundles; no strategy output and no trading ledger."""
from argparse import ArgumentParser
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import time_ns
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.btc_study_evidence import REGISTRATION, SOURCE, funding_view, observe
from scripts.capital_challenger_sources import readonly
from scripts.publish_dashboard_status import publish
from scripts.run_btc_reclaim import FINAL_WAIT, check_registration
from src.backtest.btc_reclaim import DAY, MINUTE, SLOT, WARMUP
from src.learning.research_trials import canonical, read_pinned
from src.trading.paper_funding import SCHEMA

BOOK_SCHEMA = """CREATE TABLE frames (
    coin TEXT, at INTEGER, session TEXT, state TEXT, bid REAL, ask REAL, bid_usd REAL, ask_usd REAL,
    book_venue_ms INTEGER, book_received_ms INTEGER, PRIMARY KEY(coin,at)) WITHOUT ROWID;"""
TABLES = {
    "frames": ("coin,at,session,state,bid,ask,bid_usd,ask_usd,book_venue_ms,book_received_ms", "at"),
    "paper_oracle_samples": ("coin,hour_ms,received_ms,price", "hour_ms"),
    "paper_funding_rates": ("coin,hour_ms,published_ms,received_ms,rate,conflicted", "hour_ms"),
}
MEMBERS = {"quotes.sqlite3", "funding.sqlite3", "registration.json", "paper-source.tar.gz", "manifest.json"}


def rows(db, table, bounds=None):
    cols, key = TABLES[table]
    query = f"SELECT {cols} FROM {table}"
    params = ()
    if bounds is not None:
        left, right = bounds
        query += f" WHERE coin='BTC' AND {key}>=? AND {key}<?"
        params = (left, right)
        if table == "frames":
            query += " AND at % ? IN (0,?)"
            params += (MINUTE, SLOT)
    return db.execute(query + " ORDER BY " + key, params)


def fingerprint(records):
    digest = sha256()
    count = 0
    for record in records:
        digest.update((canonical(record) + "\n").encode())
        count += 1
    return {"count": count, "sha256": digest.hexdigest()}


def snapshot(source, dest, tables, bounds):
    observed = {}
    with closing(readonly(source)) as src, closing(sqlite3.connect(dest)) as dst:
        src.execute("BEGIN")
        dst.executescript(BOOK_SCHEMA if "frames" in tables else SCHEMA)
        with dst:
            for table in tables:
                marks = ",".join("?" for _ in TABLES[table][0].split(","))
                observed[table] = fingerprint(rows(src, table, bounds))
                dst.executemany(f"INSERT INTO {table} VALUES ({marks})", rows(src, table, bounds))
    return observed


def file_hash(path):
    with path.open("rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path, expected):
    if file_hash(path) != expected:
        raise ValueError("archive SHA-256 mismatch")
    with TemporaryDirectory() as scratch, ZipFile(path) as archive:
        root = Path(scratch)
        if (len(archive.infolist()) != len(MEMBERS) or set(archive.namelist()) != MEMBERS
                or sum(item.file_size for item in archive.infolist()) > 64 * 1024 * 1024):
            raise ValueError("unexpected bundle contents")
        for name in MEMBERS:
            (root / name).write_bytes(archive.read(name))
        if file_hash(root / "paper-source.tar.gz") != SOURCE:
            raise ValueError("frozen source mismatch")
        reg = read_pinned(root / "registration.json", REGISTRATION)
        start, end = check_registration(reg, time_ns() // 1_000_000)
        meta = json.loads((root / "manifest.json").read_bytes())
        restored = {}
        for name, tables in (("quotes.sqlite3", ("frames",)),
                             ("funding.sqlite3", ("paper_oracle_samples", "paper_funding_rates"))):
            with closing(readonly(root / name)) as db:
                if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                    raise ValueError("unreadable SQLite archive")
                restored.update({table: fingerprint(rows(db, table)) for table in tables})
        if restored != meta["tables"] or not restored["frames"]["count"]:
            raise ValueError("capture rows differ after restore")
        coverage = observe(root / "quotes.sqlite3", root / "funding.sqlite3", start, end, meta["at"])
        if coverage != meta["coverage"]:
            raise ValueError("restored coverage mismatch")
        return {"at": meta["at"], "final": meta["at"] >= end + FINAL_WAIT,
                "registration": REGISTRATION, "sha256": expected, "size": path.stat().st_size, "coverage": coverage}


def checkpoint(state, quotes, study, start, end, now):
    final = now >= end + FINAL_WAIT
    label = "final" if final else str(now // DAY)
    bundle = state / f"btc-{label}.zip"
    receipt = state / "verified.json"
    if bundle.exists():
        expected = bundle.with_suffix(".sha256").read_text().strip()
        record = verify(bundle, expected)
    else:
        with TemporaryDirectory(dir=state) as scratch:
            folder = Path(scratch)
            left, right = start - WARMUP, min(end, now)
            tables = snapshot(quotes, folder / "quotes.sqlite3", ("frames",), (left, right))
            with funding_view(study / "funding.sqlite3") as view:
                tables.update(snapshot(view, folder / "funding.sqlite3",
                                       ("paper_oracle_samples", "paper_funding_rates"), (start, right)))
            coverage = observe(folder / "quotes.sqlite3", folder / "funding.sqlite3", start, end, now)
            packed = folder / "archive.zip"
            with ZipFile(packed, "x", compression=ZIP_DEFLATED) as archive:
                archive.write(state / "paper-source.tar.gz", "paper-source.tar.gz")
                archive.write(study / "registration.json", "registration.json")
                for name in ("quotes.sqlite3", "funding.sqlite3"):
                    archive.write(folder / name, name)
                archive.writestr("manifest.json", canonical({"tables": tables, "coverage": coverage, "at": now}))
            expected = file_hash(packed)
            record = verify(packed, expected)
            digest = bundle.with_suffix(".sha256")
            with digest.open("x") as f:
                f.write(expected + "\n")
            try:
                os.link(packed, bundle)
            except OSError:
                digest.unlink()
                raise
    publish(receipt, record, mode=0o600)
    print(canonical({"name": bundle.name, "sha256": record["sha256"], "final": record["final"]}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(canonical(verify(args.archive, args.sha256)))
