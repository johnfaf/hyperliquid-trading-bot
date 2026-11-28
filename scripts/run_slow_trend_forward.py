#!/usr/bin/env python3
"""Collect frozen breakout decisions, contemporaneous books and public funding."""

import argparse
from contextlib import closing
from dataclasses import astuple
from datetime import UTC, datetime
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import sqlite3
import sys
from tempfile import NamedTemporaryFile
from time import sleep, time_ns
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.backtest.slow_trend_forward import (
    COINS,
    CONTEXT_BARS,
    PROTOCOL,
    SLOT_MS,
    read_feature_input,
    read_quote,
    replay,
    setup,
)
from src.backtest.slow_trend_study import BAR, DAY, HOLD, HOUR

URL = "https://api.hyperliquid.xyz/info"
DURATION = 180 * DAY
SOURCE = (
    "scripts/run_slow_trend_forward.py",
    "src/backtest/slow_trend_forward.py",
    "src/backtest/slow_trend_study.py",
    "src/backtest/candle_exit_replay.py",
)
FAILURES = (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError)


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def now_ms():
    return time_ns() // 1_000_000


def utc(stamp):
    return datetime.fromtimestamp(stamp / 1000, UTC).isoformat()


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class PublicInfo:
    def __init__(self):
        self.opener = build_opener(NoRedirects())

    def __call__(self, params):
        if params.get("type") not in {"candleSnapshot", "l2Book", "fundingHistory"}:
            raise ValueError("unlisted public data request")
        request = Request(
            URL,
            data=encoded(params).encode(),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with self.opener.open(request, timeout=5) as response:
            payload = response.read(2_000_001)
        if len(payload) > 2_000_000:
            raise ValueError("oversized public data response")
        return json.loads(payload)


def initialize(db):
    db.execute("PRAGMA synchronous=FULL")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS manifest (id INTEGER PRIMARY KEY CHECK(id=1), definition TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS decisions (
            coin TEXT NOT NULL, slot INTEGER NOT NULL, receipt TEXT NOT NULL, PRIMARY KEY(coin,slot)
        );
        CREATE TABLE IF NOT EXISTS books (
            coin TEXT NOT NULL, slot INTEGER NOT NULL, receipt TEXT NOT NULL, PRIMARY KEY(coin,slot)
        );
        CREATE TABLE IF NOT EXISTS funding (
            coin TEXT NOT NULL, hour INTEGER NOT NULL, observed INTEGER NOT NULL,
            rate REAL NOT NULL, PRIMARY KEY(coin,hour)
        );
        CREATE TABLE IF NOT EXISTS completed_slots (slot INTEGER PRIMARY KEY);
    """)


def fingerprint():
    return sha256(b"".join((ROOT / path).read_bytes() for path in SOURCE)).hexdigest()


def arm_or_read(db, current, arm):
    row = db.execute("SELECT definition FROM manifest WHERE id=1").fetchone()
    source = fingerprint()
    if row:
        manifest = json.loads(row[0])
        if manifest["source_sha256"] != source or manifest["protocol"] != PROTOCOL:
            raise ValueError("ledger belongs to another source or protocol")
        return manifest
    if not arm:
        raise ValueError("arm the prospective ledger first")
    start = (current // BAR + 1) * BAR
    definition = {
        "protocol": PROTOCOL,
        "source_sha256": source,
        "coins": list(COINS),
        "armed_ms": current,
        "start_ms": start,
        "end_ms": start + DURATION,
        "start_utc": utc(start),
        "end_utc": utc(start + DURATION),
    }
    with db:
        db.execute("INSERT INTO manifest VALUES(1,?)", (encoded(definition),))
    return definition


def candle_sample(feed, coin, slot):
    request = {
        "type": "candleSnapshot",
        "req": {
            "coin": coin,
            "interval": "4h",
            "startTime": slot - CONTEXT_BARS * BAR,
            "endTime": slot - 1,
        },
    }
    return read_feature_input(feed(request), coin, slot)


def book_sample(feed, coin, slot, decided, *, clock, delay):
    for attempt in range(3):
        if clock() > slot + SLOT_MS:
            return None
        try:
            payload = feed({"type": "l2Book", "coin": coin})
            return read_quote(payload, coin, slot, decided, clock())
        except FAILURES:
            if attempt < 2:
                delay(0.6)
    return None


def capture_slot(db, feed, coin, slot, *, clock=now_ms, delay=sleep):
    start = clock()
    if not slot <= start <= slot + SLOT_MS:
        raise ValueError("slot cannot be reconstructed after its quote window")
    with db:
        reserved = db.execute(
            "INSERT OR IGNORE INTO decisions VALUES(?,?,?)",
            (coin, slot, encoded({"state": "interrupted_capture"})),
        ).rowcount
    if not reserved:
        return "already_reserved"
    receipt = None
    for attempt in range(2):
        try:
            bars = candle_sample(feed, coin, slot)
            if clock() > slot + SLOT_MS:
                break
            receipt = {
                **setup(bars),
                "candles": [astuple(bar) for bar in bars],
                "state": "signal_evaluated",
            }
            break
        except FAILURES:
            if not attempt:
                delay(0.6)
    if receipt is None:
        receipt = {"state": "candle_input_unavailable", "signal": None}
    decided = clock()
    receipt["decision_received_ms"] = decided
    with db:
        db.execute(
            "UPDATE decisions SET receipt=? WHERE coin=? AND slot=?",
            (encoded(receipt), coin, slot),
        )
    # An exit can be observed even when today's candle input is unavailable.
    book = book_sample(feed, coin, slot, decided, clock=clock, delay=delay)
    if book is not None:
        with db:
            db.execute("INSERT INTO books VALUES(?,?,?)", (coin, slot, encoded(book)))
    return "book_captured" if book is not None else "book_unavailable"


def funding_sample(feed, coin, first, until):
    data = feed(
        {"type": "fundingHistory", "coin": coin, "startTime": first, "endTime": until}
    )
    if not isinstance(data, list) or len(data) >= 500:
        raise ValueError("unbounded or malformed funding page")
    seen = {}
    for row in data:
        when, value = row["time"], float(row["fundingRate"])
        if (
            type(when) is not int
            or not first <= when <= until
            or row["coin"] != coin
            or not isfinite(value)
            or abs(value) > 0.1
        ):
            raise ValueError("unusable funding record")
        hour = when // HOUR * HOUR
        if hour in seen and seen[hour] != (when, value):
            raise ValueError("ambiguous funding hour")
        seen[hour] = (when, value)
    return seen


def record_funding(db, coin, data):
    with db:
        for hour, (observed, rate) in data.items():
            db.execute(
                "INSERT OR IGNORE INTO funding VALUES(?,?,?,?)",
                (coin, hour, observed, rate),
            )
            prior = db.execute(
                "SELECT observed,rate FROM funding WHERE coin=? AND hour=?",
                (coin, hour),
            ).fetchone()
            if prior != (observed, rate):
                raise ValueError("previous funding receipt changed")


def report(db, manifest, current):
    cut = current // BAR * BAR
    completed = cut if current >= cut + SLOT_MS else cut - BAR
    # Evaluation after the collector finishes can include the just-recorded slot.
    active = db.execute("SELECT 1 FROM completed_slots WHERE slot=?", (cut,)).fetchone()
    if active:
        completed = cut
    last = min(completed, manifest["end_ms"] - BAR)
    summary, trace = {}, {}
    for coin in COINS:
        records = {}
        for slot, decision, book in db.execute(
            """
            SELECT d.slot,d.receipt,b.receipt FROM decisions d
            LEFT JOIN books b ON d.slot=b.slot AND d.coin=b.coin
            WHERE d.coin=? AND d.slot<=? ORDER BY d.slot
        """,
            (coin, last),
        ):
            read = json.loads(decision)
            records[slot] = {
                "signal": read.get("signal"),
                "quote": json.loads(book) if book else None,
            }
        rates = {
            hour: (observed, rate)
            for hour, observed, rate in db.execute(
                "SELECT hour,observed,rate FROM funding WHERE coin=?", (coin,)
            )
        }
        summary[coin], trace[coin] = replay(
            records, rates, manifest["start_ms"], last, manifest["end_ms"]
        )
    state = (
        "study_closed"
        if current >= manifest["end_ms"]
        else "collecting_unapproved"
        if last >= manifest["start_ms"]
        else "awaiting_first_slot"
    )
    header = {
        **manifest,
        "last_evaluated_utc": utc(last) if last >= manifest["start_ms"] else None,
        "market_observations": summary,
        "cash_baseline": 0.0,
        "paper_approval": False,
        "live_approval": False,
        "state": state,
    }
    return header, trace


def publish(path, value):
    with NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete=False
    ) as stream:
        stream.write(encoded(value) + "\n")
        temporary = Path(stream.name)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def probe(feed, current):
    slot = current // BAR * BAR
    result = {}
    for coin in COINS:
        bars = candle_sample(feed, coin, slot)
        when = now_ms()
        book = book_sample(feed, coin, when, when, clock=now_ms, delay=sleep)
        if book is None:
            raise ValueError("no fresh top of book during probe")
        funding = funding_sample(feed, coin, slot - BAR, slot - 1)
        if set(funding) != set(range(slot - BAR, slot, HOUR)):
            raise ValueError("funding probe incomplete")
        result[coin] = {
            "completed_bars": len(bars),
            "book": "validated",
            "funding_hours": len(funding),
        }
    return {
        "state": "public_probe_ok",
        "research_observations_written": 0,
        "markets": result,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state-dir", type=Path)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--arm", action="store_true")
    modes.add_argument("--report", action="store_true")
    modes.add_argument("--probe", action="store_true")
    args = p.parse_args()
    current = now_ms()
    feed = PublicInfo()
    if args.probe:
        print(encoded(probe(feed, current)))
        return
    if args.state_dir is None:
        p.error("--state-dir is required")
    with closing(
        sqlite3.connect(args.state_dir / "observations.sqlite3", timeout=5)
    ) as db:
        initialize(db)
        manifest = arm_or_read(db, current, args.arm)
        tick = current // BAR * BAR
        status = {}
        if (
            not args.arm
            and not args.report
            and manifest["start_ms"] <= tick <= manifest["end_ms"]
        ):
            if current > tick + SLOT_MS:
                raise ValueError("too late for a prospective slot")
            if tick < manifest["end_ms"]:
                for coin in COINS:
                    status[coin] = capture_slot(db, feed, coin, tick)
                with db:
                    db.execute(
                        "INSERT OR IGNORE INTO completed_slots VALUES(?)", (tick,)
                    )
            for coin in COINS:
                try:
                    rates = funding_sample(
                        feed, coin, tick - (HOLD + 2) * BAR, now_ms()
                    )
                    record_funding(db, coin, rates)
                except FAILURES:
                    status[coin] = (
                        status.get(coin, "funding_only") + ";funding_unavailable"
                    )
        snapshot, trace = report(db, manifest, now_ms())
    publish(args.state_dir / "latest.json", snapshot)
    publish(args.state_dir / "trades.json", trace)
    if not args.arm and not args.report and snapshot["state"] == "study_closed":
        publish(args.state_dir / "closed", {"closed_utc": utc(now_ms())})
    print(
        encoded(
            {
                "state": snapshot["state"],
                "start_utc": manifest["start_utc"],
                "capture": status,
            }
        )
    )


if __name__ == "__main__":
    main()
