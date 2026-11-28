#!/usr/bin/env python3
"""Capture and test a frozen Hyperliquid BTC/ETH time-series trend hypothesis."""

import argparse
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
import sqlite3
import sys
from time import sleep

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.fetch_hyperliquid_replay_market import iso, post
from scripts.run_btc_entry_timing_lab import canonical, pinned, publish
from src.backtest.candle_exit_replay import Bar
from src.backtest.slow_trend_study import BAR, HOUR, PROTOCOL, decision, study

WINDOWS = ("2024-10-01", "2024-11-15", "2025-11-15", "2026-11-15")
COINS = ("BTC", "ETH")
SOURCE = (
    "scripts/run_slow_trend_study.py",
    "scripts/fetch_hyperliquid_replay_market.py",
    "scripts/run_btc_entry_timing_lab.py",
    "src/backtest/candle_exit_replay.py",
    "src/backtest/slow_trend_study.py",
)


def date_ms(value):
    return int(datetime.fromisoformat(value).replace(tzinfo=UTC).timestamp() * 1000)


def capture_candles(coin, start, end, fetch=post):
    bars = {}
    for lo in range(start, end, 450 * BAR):
        hi = min(end, lo + 450 * BAR)
        body = {
            "type": "candleSnapshot",
            "req": {"coin": coin, "interval": "4h", "startTime": lo, "endTime": hi - 1},
        }
        for row in fetch(body):
            t = int(row["t"])
            prices = tuple(float(row[key]) for key in "ohlcv")
            opening, high, low, last, volume = prices
            if (
                not lo <= t < hi
                or t % BAR
                or int(row["T"]) != t + BAR - 1
                or row["s"] != coin
                or row["i"] != "4h"
                or not all(map(isfinite, prices))
                or not 0 < low <= min(opening, last)
                or not high >= max(opening, last)
                or volume < 0
            ):
                raise ValueError(f"{coin}: malformed 4h candle")
            if t in bars and bars[t] != prices:
                raise ValueError(f"{coin}: conflicting 4h candles")
            bars[t] = prices
        sleep(0.08)
    return [[t, *prices] for t, prices in sorted(bars.items())]


def capture_funding(coin, start, end, fetch=post):
    events = {}
    for lo in range(start, end, 480 * HOUR):
        hi = min(end, lo + 480 * HOUR)
        query = {
            "type": "fundingHistory",
            "coin": coin,
            "startTime": lo,
            "endTime": hi - 1,
        }
        for row in fetch(query):
            observed, rate = int(row["time"]), float(row["fundingRate"])
            hour = observed // HOUR * HOUR
            if (
                row["coin"] != coin
                or not lo <= observed < hi
                or not isfinite(rate)
                or abs(rate) > 0.10
            ):
                raise ValueError(f"{coin}: invalid funding record")
            if hour in events and events[hour] != (observed, rate):
                raise ValueError(f"{coin}: conflicting funding entries for one hour")
            events[hour] = (observed, rate)
        sleep(0.08)
    return [[hour, *event] for hour, event in sorted(events.items())]


def read(raw, start, end):
    bars = [Bar(*row) for row in raw["candles"]]
    if [b.t for b in bars] != list(range(start, end, BAR)):
        raise ValueError("incomplete or discontinuous 4h candles")
    funding = {t: (observed, rate) for t, observed, rate in raw["funding"]}
    if len(funding) != len(raw["funding"]) or sorted(funding) != list(
        range(start, end, HOUR)
    ):
        raise ValueError("incomplete or discontinuous hourly funding")
    return bars, funding


def capture(db, label, coin, start, end, offline):
    name = f"{label}_{coin}"
    stored = pinned(db, name)
    if stored is None:
        if offline:
            raise ValueError(f"no sealed capture: {name}")
        candles = capture_candles(coin, start, end)
        rates = capture_funding(coin, start, end)
        stored = {"candles": candles, "funding": rates}
        read(stored, start, end)
        pinned(db, name, stored)
        print(
            f"Captured {name}: {len(candles)} bars, {len(rates)} funding hours.",
            file=sys.stderr,
            flush=True,
        )
    return read(stored, start, end)


def run(db, *, offline=False):
    warm, start, split, end = (date_ms(day) for day in WINDOWS)
    db.execute("""CREATE TABLE IF NOT EXISTS evidence (
        name TEXT PRIMARY KEY, receipt TEXT NOT NULL, checksum TEXT NOT NULL
    )""")
    frozen = {
        "protocol": PROTOCOL,
        "windows_utc": list(WINDOWS),
        "primary": "BTC",
        "cross_check": "ETH",
        "source_sha256": sha256(
            b"".join((ROOT / path).read_bytes() for path in SOURCE)
        ).hexdigest(),
    }
    old = pinned(db, "protocol")
    if old and any(old[key] != value for key, value in frozen.items()):
        raise ValueError("frozen source or dates differ")
    if not old and offline:
        raise ValueError("no frozen study available")
    manifest = old or pinned(
        db, "protocol", {**frozen, "frozen_at": datetime.now(UTC).isoformat()}
    )
    early, cal, held, trace = {}, {}, {}, {}
    for coin in COINS:
        bars, funding = capture(db, "calibration", coin, warm, split, offline)
        early[coin] = bars
        cal[coin], trace[f"calibration_{coin}"] = study(bars, funding, start, split)
    # No model selection; store that the original fixed rule crossed the research boundary.
    lock = {
        "source_sha256": manifest["source_sha256"],
        "start": iso(split),
        "rule": PROTOCOL,
    }
    if offline and pinned(db, "holdout_lock") != lock:
        raise ValueError("no verified holdout lock")
    if not offline:
        pinned(db, "holdout_lock", lock)
    for coin in COINS:
        bars, funding = capture(db, "holdout", coin, split, end, offline)
        if bars[0].t != early[coin][-1].t + BAR:
            raise ValueError("folds are not contiguous")
        held[coin], trace[f"holdout_{coin}"] = study(
            early[coin] + bars, funding, split, end
        )
    checks = decision(cal["BTC"], held["BTC"], held["ETH"])
    return {
        **manifest,
        "calibration": cal,
        "holdout": held,
        "decision": checks,
        "fill_proof": "four_hour_candle_proxy_only",
        "cash_baseline": 0.0,
        "notional_cap": 75.0,
        "market_checksum": dict(
            db.execute(
                "SELECT name,checksum FROM evidence WHERE name LIKE 'calibration_%' OR name LIKE 'holdout_%'"
            )
        ),
    }, trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state-dir", type=Path, required=True)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    path = args.state_dir.resolve() / "study.sqlite3"
    db = (
        sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
        if args.offline
        else sqlite3.connect(path)
    )
    with closing(db):
        report, trace = run(db, offline=args.offline)
    publish(args.state_dir / "latest.json", report)
    publish(args.state_dir / "trades.json", trace)
    print(canonical(report))


if __name__ == "__main__":
    main()
