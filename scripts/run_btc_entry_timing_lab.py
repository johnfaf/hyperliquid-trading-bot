#!/usr/bin/env python3
"""Freeze, capture and replay a BTC entry timing study using public Hyperliquid data."""

import argparse
from contextlib import closing
from datetime import UTC, date, datetime
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.fetch_hyperliquid_replay_market import (
    BAR,
    DAY,
    HOUR,
    WARMUP,
    fetch_candles,
    fetch_funding,
    iso,
)
from src.backtest.candle_exit_replay import Bar
from src.backtest.entry_timing_lab import PROTOCOL, calibration, holdout, replay
from src.backtest.range_rejection_replay import range_rejection_decisions

DAYS = 21
SOURCE = (
    "scripts/run_btc_entry_timing_lab.py",
    "scripts/fetch_hyperliquid_replay_market.py",
    "src/backtest/entry_timing_lab.py",
    "src/backtest/range_rejection_replay.py",
    "src/backtest/candle_exit_replay.py",
    "src/backtest/candle_backtester.py",
    "src/signals/range_rejection.py",
)


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(raw):
    return sha256(raw.encode()).hexdigest()


def pinned(db, key, value=None):
    if value is not None:
        encoded = canonical(value)
        with db:
            db.execute(
                "INSERT OR IGNORE INTO evidence VALUES(?,?,?)",
                (key, encoded, digest(encoded)),
            )
    row = db.execute(
        "SELECT receipt, checksum FROM evidence WHERE name=?", (key,)
    ).fetchone()
    if not row:
        return None
    text, checksum = row
    if digest(text) != checksum or (value is not None and canonical(value) != text):
        raise ValueError(f"locked evidence mismatch: {key}")
    return json.loads(text)


def register(db, end, now, offline):
    at = int(datetime(end.year, end.month, end.day, tzinfo=UTC).timestamp() * 1000)
    if end > now.date():
        raise ValueError("end must be a completed UTC day boundary")
    db.execute("""CREATE TABLE IF NOT EXISTS evidence (
        name TEXT PRIMARY KEY, receipt TEXT NOT NULL, checksum TEXT NOT NULL
    )""")
    declared = {
        "protocol": PROTOCOL,
        "market": "Hyperliquid BTC perpetual",
        "signal": "frozen_failed_breakout",
        "start_ms": at - 2 * DAYS * DAY,
        "split_ms": at - DAYS * DAY,
        "end_ms": at,
        "source_sha256": sha256(
            b"".join((ROOT / path).read_bytes() for path in SOURCE)
        ).hexdigest(),
    }
    existing = pinned(db, "protocol")
    if existing:
        if any(existing[key] != item for key, item in declared.items()):
            raise ValueError("dates or source differ from pinned protocol")
        return existing
    if offline:
        raise ValueError("no frozen protocol to reproduce")
    return pinned(db, "protocol", {**declared, "frozen_at": now.isoformat()})


def read_market(chunk, begin, end):
    first = begin - WARMUP * BAR
    bars = [Bar(*row) for row in chunk["bars"]]
    if [bar.t for bar in bars] != list(range(first, end, BAR)):
        raise ValueError("incomplete or irregular BTC candles")
    funding = {hour: (stamp, rate) for hour, stamp, rate in chunk["funding"]}
    if len(funding) != len(chunk["funding"]) or set(funding) != set(
        range(first, end, HOUR)
    ):
        raise ValueError("incomplete BTC funding")
    return bars, funding


def market(db, name, start, end, offline):
    chunk = pinned(db, name)
    if not chunk:
        if offline:
            raise ValueError(f"no stored {name} market data")
        first = start - WARMUP * BAR
        bars = fetch_candles("BTC", first, end)
        funding = fetch_funding("BTC", first, end)
        chunk = {
            "bars": [[t, *prices] for t, prices in sorted(bars.items())],
            "funding": [[t, *receipt] for t, receipt in sorted(funding.items())],
        }
        read_market(chunk, start, end)
        pinned(db, name, chunk)
    return read_market(chunk, start, end)


def publish(path, value):
    with NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete=False
    ) as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write("\n")
        temporary = Path(stream.name)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run(db, end, now, offline):
    manifest = register(db, end, now, offline)
    start, split, finish = (manifest[key] for key in ("start_ms", "split_ms", "end_ms"))
    bars, funding = market(db, "calibration_market", start, split, offline)
    decisions, ratios = range_rejection_decisions(bars)
    dev = replay(bars, decisions, ratios, funding, start, split)
    choose = calibration(dev, start, split)
    stored = pinned(db, "selection")
    if stored and stored["calibration"] != choose:
        raise ValueError("cannot reproduce locked selection")
    if not stored:
        if offline:
            raise ValueError("no frozen selection to reproduce")
        stored = pinned(
            db,
            "selection",
            {"calibration": choose, "frozen_at": datetime.now(UTC).isoformat()},
        )
    # Never request or inspect this segment before the candidate (including cash) is fixed.
    later, funding_later = market(db, "holdout_market", split, finish, offline)
    if bars[-WARMUP:] != later[:WARMUP] or any(
        funding[hour] != funding_later[hour]
        for hour in funding.keys() & funding_later.keys()
    ):
        raise ValueError("calibration and holdout warmup disagree")
    joined = bars + later[WARMUP:]
    decisions, ratios = range_rejection_decisions(joined)
    test = replay(joined, decisions, ratios, funding_later, split, finish)
    report = {
        **manifest,
        "calibration": choose,
        "selection_frozen_at": stored["frozen_at"],
        "calibration_period": [iso(start), iso(split)],
        "holdout_period": [iso(split), iso(finish)],
        "holdout": holdout(test, choose["selected"], split, finish),
        "funding_coverage_hours": [len(funding), len(funding_later)],
        "bar_counts_including_context": [len(bars), len(later)],
        "fill_proof": "candle_proxy_only",
        "paper_approval": False,
        "live_approval": False,
        "market_receipts": dict(
            db.execute(
                "SELECT name, checksum FROM evidence WHERE name IN ('calibration_market','holdout_market')"
            )
        ),
    }
    return report, {"calibration": dev, "holdout": test}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", required=True, type=Path)
    parser.add_argument(
        "--end", required=True, type=date.fromisoformat, help="exclusive UTC date"
    )
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.offline and not (args.state_dir / "study.sqlite3").is_file():
        parser.error("no stored study")
    path = args.state_dir.resolve() / "study.sqlite3"
    connection = (
        sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=8)
        if args.offline
        else sqlite3.connect(path, timeout=8)
    )
    with closing(connection) as db:
        report, ledger = run(db, args.end, datetime.now(UTC), args.offline)
    publish(args.state_dir / "opportunities.json", ledger)
    publish(args.state_dir / "latest.json", report)
    print(
        canonical(
            {
                "calibration": report["calibration"]["selected"],
                "holdout_period": report["holdout_period"],
                "holdout": report["holdout"],
                "source_sha256": report["source_sha256"],
            }
        )
    )


if __name__ == "__main__":
    main()
