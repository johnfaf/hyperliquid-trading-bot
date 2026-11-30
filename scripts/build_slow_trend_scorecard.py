#!/usr/bin/env python3
"""Produce an independently frozen scorecard from the read-only quote ledger."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_slow_trend_forward import now_ms, publish, utc
from src.backtest.slow_trend_forward import COINS, SLOT_MS
from src.backtest.slow_trend_scorecard import (
    MIN_CLOSES,
    MIN_COVERAGE,
    MIN_PAIRS,
    PROTOCOL,
    score_coin,
)
from src.backtest.slow_trend_study import BAR

SOURCE = (
    "scripts/build_slow_trend_scorecard.py",
    "src/backtest/slow_trend_scorecard.py",
    "src/backtest/slow_trend_forward.py",
    "src/backtest/slow_trend_study.py",
)


def freeze(db, state, manifest, current, arm, *, next_slot=False):
    path = state / "definition.json"
    expected = {
        "protocol": PROTOCOL,
        "collector_sha256": manifest["source_sha256"],
        "collector_start_ms": manifest["start_ms"],
        "end_ms": manifest["end_ms"],
        "source_sha256": sha256(
            b"".join((ROOT / name).read_bytes() for name in SOURCE)
        ).hexdigest(),
        "min_closes": MIN_CLOSES,
        "min_pairs": MIN_PAIRS,
        "min_coverage": MIN_COVERAGE,
    }
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if any(saved.get(k) != v for k, v in expected.items()):
            raise ValueError("scorecard belongs to another frozen study")
        if (
            not manifest["start_ms"] <= saved["start_ms"] < manifest["end_ms"]
            or saved["start_ms"] % BAR
        ):
            raise ValueError("invalid frozen scorecard window")
        return saved
    start = (
        max(manifest["start_ms"], (current // BAR + 1) * BAR)
        if next_slot
        else manifest["start_ms"]
    )
    if (
        not arm
        or not current < start < manifest["end_ms"]
        or db.execute(
            "SELECT 1 FROM decisions WHERE slot>=? LIMIT 1", (start,)
        ).fetchone()
    ):
        raise ValueError(
            "freeze the benchmark before the first prospective observation"
        )
    result = {**expected, "start_ms": start, "frozen_utc": utc(current)}
    publish(path, result)
    return result


def build(db, definition, now):
    start, end = (definition[key] for key in ("start_ms", "end_ms"))
    through = min((now - SLOT_MS) // BAR * BAR, end - BAR)
    result = {}
    alerts = []
    for coin in COINS:
        records = {}
        for slot, receipt, book in db.execute(
            """
            SELECT d.slot,d.receipt,b.receipt FROM decisions d
            LEFT JOIN books b ON b.coin=d.coin AND b.slot=d.slot
            WHERE d.coin=? AND d.slot BETWEEN ? AND ?
        """,
            (coin, start, through),
        ):
            read = json.loads(receipt)
            records[slot] = {
                **{
                    key: read.get(key)
                    for key in ("signal", "trend", "prior_range_fraction")
                },
                "quote": json.loads(book) if book else None,
            }
        funding = {
            t: (observed, rate)
            for t, observed, rate in db.execute(
                "SELECT hour,observed,rate FROM funding WHERE coin=?", (coin,)
            )
        }
        result[coin], issues = score_coin(records, funding, start, through, end)
        for kind, slot in issues:
            # Do not send the last capture-gap warning on a permanently closed study.
            if kind != "capture_gap" or now < end:
                alerts.append(
                    {
                        "id": f"{coin}:{kind}:{slot}",
                        "coin": coin,
                        "kind": kind,
                        "utc": utc(slot),
                    }
                )
    return {
        **definition,
        "reported_utc": utc(now),
        "start_utc": utc(start),
        "through_utc": utc(through) if through >= start else None,
        "state": (
            "Complete; research only"
            if now >= end
            else "Collecting"
            if through >= start
            else "Awaiting first capture"
        ),
        "markets": result,
        "alerts": alerts,
        "paper_approval": False,
        "live_approval": False,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ledger", type=Path, required=True)
    p.add_argument("--state-dir", type=Path, required=True)
    p.add_argument("--arm", action="store_true")
    p.add_argument(
        "--next-slot",
        action="store_true",
        help="start a new benchmark tranche after existing observations",
    )
    args = p.parse_args()
    if args.next_slot and not args.arm:
        p.error("--next-slot requires --arm")
    now = now_ms()
    with closing(
        sqlite3.connect(
            args.ledger.resolve().as_uri() + "?mode=ro", uri=True, timeout=5
        )
    ) as db:
        db.execute("BEGIN")
        manifest = json.loads(
            db.execute("SELECT definition FROM manifest WHERE id=1").fetchone()[0]
        )
        definition = freeze(
            db, args.state_dir, manifest, now, args.arm, next_slot=args.next_slot
        )
        result = build(db, definition, now)
    publish(args.state_dir / "latest.json", result)
    print(
        json.dumps(
            {
                "state": result["state"],
                "frozen_utc": definition["frozen_utc"],
                "alerts": len(result["alerts"]),
            }
        )
    )


if __name__ == "__main__":
    main()
