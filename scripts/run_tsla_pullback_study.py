#!/usr/bin/env python3
"""Apply the previously fixed daily pullback hypothesis to TSLA only."""

import argparse
from contextlib import closing
from datetime import UTC, date, datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import sys
from time import sleep
from urllib.parse import urlencode
from urllib.request import Request
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_btc_entry_timing_lab import canonical, pinned, publish
from scripts.run_stock_exit_retry_holdout import capture_window
from scripts.run_stock_orb_replay import History
from scripts.run_stock_pullback_holdout import capture_market, evaluate, read_market
from src.backtest.stock_pullback import RULE, proposals, quote_days

PROTOCOL = "tsla_frozen_daily_pullback_v1"
WINDOWS = {
    "calibration": ("2025-02-03", "2025-06-02", "2026-01-02"),
    "holdout": ("2025-09-02", "2026-01-02", "2026-09-01"),
}
SOURCE = (
    "scripts/run_tsla_pullback_study.py",
    "scripts/run_stock_exit_retry_holdout.py",
    "scripts/run_stock_pullback_holdout.py",
    "scripts/run_stock_orb_replay.py",
    "src/backtest/stock_pullback.py",
    "src/backtest/stock_entry_lab.py",
    "src/backtest/stock_range_reversal.py",
    "src/backtest/stock_orb.py",
    "src/trading/stock_orb.py",
)
ENDPOINTS = {
    "calendar": "https://paper-api.alpaca.markets/v2/calendar",
    "bars": "https://data.alpaca.markets/v2/stocks/TSLA/bars",
    "quotes": "https://data.alpaca.markets/v2/stocks/TSLA/quotes",
}


class TSLAHistory(History):
    def get(self, endpoint, **query):
        url = ENDPOINTS[endpoint]
        req = Request(url + "?" + urlencode(query), headers=self.headers, method="GET")
        with self.client.open(req, timeout=8) as response:
            content = response.read(2_000_001)
        if len(content) > 2_000_000:
            raise ValueError("historical response exceeds bound")
        sleep(0.09)
        return json.loads(content)


def definition(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS evidence(name TEXT PRIMARY KEY, receipt TEXT NOT NULL, checksum TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS quote_windows(slot INTEGER PRIMARY KEY, receipt BLOB NOT NULL, checksum TEXT NOT NULL);
    """)
    source = sha256(b"".join((ROOT / name).read_bytes() for name in SOURCE)).hexdigest()
    return pinned(
        db,
        "protocol",
        {
            "protocol": PROTOCOL,
            "symbol": "TSLA",
            "source_sha256": source,
            "daily_feed": "iex",
            "quote_feed": "sip",
            "rule": RULE,
            "windows": {label: list(w) for label, w in WINDOWS.items()},
        },
    )


class QuoteWindows:
    def __init__(self, db, slots):
        self.db, self.slots = db, slots

    def __contains__(self, day):
        return day in self.slots

    def get(self, day):
        if day not in self.slots:
            return None
        receipt, digest = self.db.execute(
            "SELECT receipt,checksum FROM quote_windows WHERE slot=?",
            (self.slots[day],),
        ).fetchone()
        raw = zlib.decompress(receipt)
        if sha256(raw).hexdigest() != digest:
            raise ValueError("sealed quote receipt changed")
        return json.loads(raw)


def captured_quotes(db, feed, days, needed):
    slots = {}
    for i in needed:
        day = days[i]
        row = db.execute(
            "SELECT 1 FROM quote_windows WHERE slot=?", (day.slot,)
        ).fetchone()
        if row:
            slots[day.day] = day.slot
            continue
        try:
            sample = capture_window(feed, "sip", day.slot)
            raw = canonical(sample).encode()
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(
                f"TSLA {day.day} could not verify the full quote window: {type(error).__name__}",
                file=sys.stderr,
            )
            continue
        with db:
            db.execute(
                "INSERT INTO quote_windows VALUES(?,?,?)",
                (day.slot, zlib.compress(raw), sha256(raw).hexdigest()),
            )
        slots[day.day] = day.slot
    return QuoteWindows(db, slots)


def run(db, source):
    manifest = definition(db)
    data, trace = {}, {}
    for label, fixed in WINDOWS.items():
        warm, start, end = map(date.fromisoformat, fixed)
        if label == "holdout":
            pinned(
                db,
                "holdout_lock",
                {
                    "rule": RULE,
                    "source_sha256": manifest["source_sha256"],
                    "start": str(start),
                },
            )
        raw = pinned(db, label)
        if not raw:
            raw = capture_market(source, warm, end)
            read_market(raw, warm, start, end)
            pinned(db, label, raw)
        days = read_market(raw, warm, start, end)
        plans = proposals(days, str(start))
        needed = quote_days(days, str(start), plans)
        windows = captured_quotes(db, source, days, needed)
        report, trace[label] = evaluate(
            {"start": str(start)}, days, plans, windows, needed, datetime.now(UTC)
        )
        report.pop("published_at")
        data[label] = report
    return {
        **manifest,
        "results": data,
        "paper_approval": False,
        "live_approval": False,
    }, trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state-dir", type=Path, required=True)
    args = p.parse_args()
    key, secret = (os.getenv(k) for k in ("STOCK_PAPER_KEY", "STOCK_PAPER_SECRET"))
    if not key or not secret or os.getenv("STOCK_PAPER_SEND_ORDERS") != "false":
        p.error("no read-only stock research credentials")
    with closing(sqlite3.connect(args.state_dir / "study.sqlite3", timeout=5)) as db:
        report, trace = run(db, TSLAHistory(key, secret))
    publish(args.state_dir / "latest.json", report)
    publish(args.state_dir / "trades.json", trace)
    print(canonical(report))


if __name__ == "__main__":
    main()
