#!/usr/bin/env python3
"""Record a timely BTC shadow observation. Public data only; no order interface."""

import argparse
from contextlib import closing
import json
from math import isfinite
from pathlib import Path
import sqlite3
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.fetch_hyperliquid_replay_market import (
    BAR,
    DAY,
    WARMUP,
    fetch_candles,
    post,
)
from scripts.run_btc_entry_timing_lab import canonical, pinned
from src.backtest.candle_exit_replay import Bar
from src.backtest.entry_timing_lab import PROTOCOL
from src.backtest.range_rejection_replay import range_rejection_decisions

MAX_DELAY_MS = 120_000
MAX_QUOTE_AGE_MS = 10_000


def top(book, received):
    when = book["time"]
    bid, ask = book["levels"][0][0], book["levels"][1][0]
    bp, ap, bs, az = (float(i) for i in (bid["px"], ask["px"], bid["sz"], ask["sz"]))
    if (
        book["coin"] != "BTC"
        or type(when) is not int
        or not 0 <= received - when <= MAX_QUOTE_AGE_MS
        or not all(isfinite(i) and i > 0 for i in (bp, ap, bs, az))
        or bp > ap
    ):
        raise ValueError("stale or invalid L2 book")
    return {
        "exchange_timestamp_ms": when,
        "received_ms": received,
        "bid": bp,
        "ask": ap,
        "bid_size": bs,
        "ask_size": az,
    }


def observe(db, sealed, now, *, get_bars=fetch_candles, get_book=post, clock=None):
    clock = clock or (lambda: time.time_ns() // 1_000_000)
    cutoff = now // BAR * BAR
    if now - cutoff > MAX_DELAY_MS:
        raise ValueError("capture only within two minutes of a completed 15-minute bar")
    manifest = pinned(sealed, "protocol")
    if not manifest or manifest.get("protocol") != PROTOCOL:
        raise ValueError("sealed timing study required")
    study = (manifest["source_sha256"], manifest["end_ms"])
    db.execute(
        "CREATE TABLE IF NOT EXISTS shadow (decision_ms INTEGER PRIMARY KEY, receipt TEXT NOT NULL)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS shadow_study (slot INTEGER PRIMARY KEY CHECK(slot=1), source TEXT, end INTEGER)"
    )
    with db:
        db.execute("INSERT OR IGNORE INTO shadow_study VALUES(1,?,?)", study)
    if (
        db.execute("SELECT source,end FROM shadow_study WHERE slot=1").fetchone()
        != study
    ):
        raise ValueError("use a separate shadow ledger for each frozen study")
    prior = db.execute(
        "SELECT receipt FROM shadow WHERE decision_ms=?", (cutoff,)
    ).fetchone()
    if prior:
        return json.loads(prior[0]), False
    freeze = pinned(sealed, "selection")
    latest = pinned(sealed, "holdout_market")
    if not freeze or not latest:
        raise ValueError("completed timing study required")
    end = manifest["end_ms"]
    if not end < cutoff <= end + 14 * DAY:
        raise ValueError("shadow cutoff must follow this study and be within 14 days")
    first = pinned(sealed, "calibration_market")
    initial = [Bar(*row) for row in first["bars"] + latest["bars"][WARMUP:]]
    extension = get_bars("BTC", end, cutoff)
    if sorted(extension) != list(range(end, cutoff, BAR)):
        raise ValueError("missing completed forward BTC bar")
    bars = initial + [Bar(t, *extension[t]) for t in sorted(extension)]
    decisions, ratios = range_rejection_decisions(bars)
    decision = decisions[-1]
    # A research candidate never publishes an order. Even when one exists, abstain
    # in this recorder and retain the quotes needed for separate validation.
    try:
        book = get_book({"type": "l2Book", "coin": "BTC"})
        received = clock()
        quote = top(book, received)
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        received, quote = clock(), None
    if not cutoff <= received <= cutoff + MAX_DELAY_MS:
        raise ValueError("capture completed too late")
    receipt = {
        "protocol": PROTOCOL,
        "recorded_at_ms": received,
        "decision_ms": cutoff,
        "bar_closed_ms": bars[-1].t + BAR,
        "study_source_sha256": manifest["source_sha256"],
        "calibration_pick": freeze["calibration"]["selected"],
        "side": decision.side,
        "signal_close": bars[-1].close,
        "prior_atr_pct": decision.atr_pct,
        "volume_ratio": ratios[-1],
        "regime": decision.regime,
        "l2_quote": quote,
        "state": "quote_observed_no_orders" if quote else "missing_quote_no_orders",
        "order_submitted": False,
        "paper_approval": False,
        "live_approval": False,
    }
    with db:
        created = (
            db.execute(
                "INSERT OR IGNORE INTO shadow VALUES(?,?)", (cutoff, canonical(receipt))
            ).rowcount
            == 1
        )
    persisted = db.execute(
        "SELECT receipt FROM shadow WHERE decision_ms=?", (cutoff,)
    ).fetchone()[0]
    return json.loads(persisted), created


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--shadow-db", type=Path, required=True)
    args = p.parse_args()
    if args.study.resolve() == args.shadow_db.resolve():
        p.error("shadow ledger must be separate from the frozen study")
    with closing(
        sqlite3.connect(args.study.resolve().as_uri() + "?mode=ro", uri=True)
    ) as sealed:
        with closing(sqlite3.connect(args.shadow_db, timeout=5)) as shadow:
            receipt, created = observe(shadow, sealed, time.time_ns() // 1_000_000)
    print(canonical({"created": created, **receipt}))


if __name__ == "__main__":
    main()
