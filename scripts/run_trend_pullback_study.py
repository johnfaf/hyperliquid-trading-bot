#!/usr/bin/env python3
"""Fresh-date trend retest study using Binance's public USD-M futures archive."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
from datetime import date, datetime, UTC
from hashlib import sha256
from io import BytesIO, TextIOWrapper
from math import isfinite
from pathlib import Path
import sqlite3
import sys
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_btc_entry_timing_lab import canonical, pinned, publish
from scripts.run_slow_trend_study import date_ms, read
from src.backtest.slow_trend_study import BAR, HOUR
from src.backtest.trend_pullback_study import PROTOCOL, assess, compare_entries

BASE = "https://data.binance.vision/data/futures/um/monthly/"
DATES = ("2022-10-01", "2023-01-01", "2024-01-01", "2024-09-01")
COINS = ("BTCUSDT", "ETHUSDT")
FUNDING_INTERVAL = 8 * HOUR
MAX_ARCHIVE = 1_000_000
SOURCE = (
    "scripts/run_trend_pullback_study.py",
    "scripts/run_slow_trend_study.py",
    "scripts/run_btc_entry_timing_lab.py",
    "src/backtest/slow_trend_study.py",
    "src/backtest/trend_pullback_study.py",
    "src/backtest/candle_exit_replay.py",
)


def months(start, end):
    cursor = date.fromisoformat(start)
    stop = date.fromisoformat(end)
    while cursor < stop:
        yield cursor.strftime("%Y-%m")
        cursor = date(cursor.year + (cursor.month == 12), cursor.month % 12 + 1, 1)


def download(path, maximum):
    with urlopen(BASE + path, timeout=12) as response:
        if not response.geturl().startswith(BASE):
            raise ValueError("unexpected archive source")
        data = response.read(maximum + 1)
    if len(data) > maximum:
        raise ValueError("archive exceeds bounded length")
    return data


def get_archive(job):
    kind, symbol, month = job
    stem = (
        f"{symbol}-4h-{month}" if kind == "klines" else f"{symbol}-fundingRate-{month}"
    )
    name = stem + ".zip"
    path = f"{kind}/{symbol}/" + ("4h/" if kind == "klines" else "") + name
    checksum, filename = download(path + ".CHECKSUM", 300).decode("ascii").split()
    data = download(path, MAX_ARCHIVE)
    if filename != name or sha256(data).hexdigest() != checksum.lower():
        raise ValueError(f"archive checksum mismatch: {name}")
    with ZipFile(BytesIO(data)) as archive:
        (info,) = archive.infolist()
        if info.filename != stem + ".csv" or info.file_size > MAX_ARCHIVE:
            raise ValueError(f"unexpected archive member: {name}")
        with (
            archive.open(info) as stream,
            TextIOWrapper(stream, encoding="utf-8", newline="") as decoded,
        ):
            header, *rows = csv.reader(decoded)
    columns = (
        ["open_time", "open", "high", "low", "close", "volume", "close_time"]
        if kind == "klines"
        else [
            "calc_time",
            "funding_interval_hours",
            "last_funding_rate",
        ]
    )
    if header[: len(columns)] != columns or not rows:
        raise ValueError(f"unexpected archive schema: {name}")
    return kind, name, checksum.lower(), rows


def normalize(candle_rows, funding_rows, start, end):
    candles = {}
    for row in candle_rows:
        stamp = int(row[0])
        o, high, low, c, vol = (float(v) for v in row[1:6])
        if (
            stamp in candles
            or not start <= stamp < end
            or int(row[6]) != stamp + BAR - 1
            or not all(map(isfinite, (o, high, low, c, vol)))
            or not 0 < low <= min(o, c)
            or high < max(o, c)
            or vol < 0
        ):
            raise ValueError("invalid or duplicate 4h price data")
        candles[stamp] = [stamp, o, high, low, c, vol]
    booked = {}
    for row in funding_rows:
        observed, hours, rate = int(row[0]), int(row[1]), float(row[2])
        slot = observed // FUNDING_INTERVAL * FUNDING_INTERVAL
        if (
            hours != 8
            or slot in booked
            or not start <= slot < end
            or not 0 <= observed - slot < HOUR
            or not isfinite(rate)
            or abs(rate) > 0.1
        ):
            raise ValueError("ambiguous, duplicate or invalid scheduled funding")
        booked[slot] = [slot, observed, rate]
    if set(booked) != set(range(start, end, FUNDING_INTERVAL)):
        raise ValueError("missing scheduled funding, no zero-fill")
    # Pad only hours without settlement, so the common pricing model needs no venue change.
    funding = [booked.get(t, [t, t, 0.0]) for t in range(start, end, HOUR)]
    result = {"candles": [candles[t] for t in sorted(candles)], "funding": funding}
    read(result, start, end)
    return result


def capture(db, label, symbol, begin, stop, offline):
    start, end = date_ms(begin), date_ms(stop)
    key = f"{label}_{symbol}"
    receipt = pinned(db, key)
    if receipt is None:
        if offline:
            raise ValueError("frozen venue capture is missing")
        jobs = [
            (kind, symbol, month)
            for kind in ("klines", "fundingRate")
            for month in months(begin, stop)
        ]
        data, archives = {"klines": [], "fundingRate": []}, {}
        with ThreadPoolExecutor(max_workers=6) as executor:
            for kind, name, fingerprint, rows in executor.map(get_archive, jobs):
                archives[name] = fingerprint
                data[kind].extend(rows)
        receipt = {
            **normalize(data["klines"], data["fundingRate"], start, end),
            "archives": archives,
        }
        pinned(db, key, receipt)
        print(
            f"Sealed {key}: {len(archives)} verified archives, {len(receipt['candles'])} bars.",
            file=sys.stderr,
            flush=True,
        )
    return read(receipt, start, end)


def experiment(db, *, offline=False):
    warm, begin, split, finish = DATES
    first, boundary, end = (date_ms(value) for value in (begin, split, finish))
    db.execute(
        "CREATE TABLE IF NOT EXISTS evidence(name TEXT PRIMARY KEY, receipt TEXT NOT NULL, checksum TEXT NOT NULL)"
    )
    protocol = {
        "protocol": PROTOCOL,
        "dates_utc": list(DATES),
        "assets": list(COINS),
        "venue": "Binance USD-M archive",
        "source_sha256": sha256(
            b"".join((ROOT / f).read_bytes() for f in SOURCE)
        ).hexdigest(),
    }
    sealed = pinned(db, "protocol")
    if sealed and any(sealed[key] != value for key, value in protocol.items()):
        raise ValueError("source or dates differ from locked experiment")
    if not sealed and offline:
        raise ValueError("missing sealed experiment")
    definition = sealed or pinned(
        db, "protocol", {**protocol, "sealed_at": datetime.now(UTC).isoformat()}
    )
    early, dev, hold, traces = {}, {}, {}, {}
    for symbol in COINS:
        rows, rates = capture(db, "calibration", symbol, warm, split, offline)
        early[symbol] = rows
        dev[symbol], traces[f"calibration_{symbol}"] = compare_entries(
            rows, rates, first, boundary
        )
    lock = {
        "variant": "confirmed_retest",
        "cutoff": split,
        "source_sha256": protocol["source_sha256"],
    }
    if offline:
        if pinned(db, "holdout_lock") != lock:
            raise ValueError("missing frozen holdout definition")
    else:
        pinned(db, "holdout_lock", lock)
    for symbol in COINS:
        rows, rates = capture(db, "holdout", symbol, split, finish, offline)
        hold[symbol], traces[f"holdout_{symbol}"] = compare_entries(
            early[symbol] + rows, rates, boundary, end
        )
    return {
        **definition,
        "calibration": dev,
        "holdout": hold,
        "decision": assess(dev, hold),
        "fill_evidence": "candle_proxy_only",
        "cash": 0.0,
        "per_position_cap": 75.0,
        "captures": dict(
            db.execute("SELECT name,checksum FROM evidence WHERE name LIKE '%USDT'")
        ),
    }, traces


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state-dir", required=True, type=Path)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    path = args.state_dir.resolve() / "study.sqlite3"
    db = (
        sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
        if args.offline
        else sqlite3.connect(path)
    )
    with closing(db):
        summary, traces = experiment(db, offline=args.offline)
    publish(args.state_dir / "latest.json", summary)
    publish(args.state_dir / "trades.json", traces)
    print(canonical(summary["decision"]))


if __name__ == "__main__":
    main()
