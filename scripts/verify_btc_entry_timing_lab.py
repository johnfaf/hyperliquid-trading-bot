"""Verify frozen BTC research on a different Python/NumPy runtime without recapturing."""

import argparse
from contextlib import closing
from datetime import UTC, date, datetime
import json
from math import isclose
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_btc_entry_timing_lab import (
    WARMUP,
    canonical,
    iso,
    market,
    pinned,
    register,
)
from src.backtest.entry_timing_lab import calibration, holdout, replay
from src.backtest.range_rejection_replay import range_rejection_decisions


def compare(expected, observed, path="receipt"):
    if type(expected) is not type(observed):
        raise ValueError(f"type mismatch at {path}")
    if isinstance(expected, dict) and expected.keys() == observed.keys():
        for key in expected:
            compare(expected[key], observed[key], f"{path}.{key}")
    elif isinstance(expected, list) and len(expected) == len(observed):
        for i, (a, b) in enumerate(zip(expected, observed, strict=True)):
            compare(a, b, f"{path}[{i}]")
    elif isinstance(expected, float):
        # Accumulation can vary by a few ULPs across Python/NumPy versions.
        # Time, fill and opportunity counts, selections and other discrete states remain exact.
        if not isclose(expected, observed, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"numeric mismatch at {path}")
    elif expected != observed:
        raise ValueError(f"mismatch at {path}")


def verify(db, report, opportunities):
    end = date.fromisoformat(report["holdout_period"][1][:10])
    manifest = register(db, end, datetime.now(UTC), offline=True)
    start, split, finish = (manifest[k] for k in ("start_ms", "split_ms", "end_ms"))
    stored = pinned(db, "selection")
    early, funding = market(db, "calibration_market", start, split, True)
    late, funding_late = market(db, "holdout_market", split, finish, True)
    if early[-WARMUP:] != late[:WARMUP] or any(
        funding[t] != funding_late[t] for t in funding.keys() & funding_late.keys()
    ):
        raise ValueError("calibration and holdout warm-up disagree")
    decisions, ratios = range_rejection_decisions(early)
    dev = replay(early, decisions, ratios, funding, start, split)
    choice = calibration(dev, start, split)
    compare(stored["calibration"], choice, "frozen_calibration")
    joined = early + late[WARMUP:]
    decisions, ratios = range_rejection_decisions(joined)
    test = replay(joined, decisions, ratios, funding_late, split, finish)
    expected = {
        **manifest,
        "calibration": choice,
        "selection_frozen_at": stored["frozen_at"],
        "calibration_period": [iso(start), iso(split)],
        "holdout_period": [iso(split), iso(finish)],
        "holdout": holdout(test, choice["selected"], split, finish),
        "funding_coverage_hours": [len(funding), len(funding_late)],
        "bar_counts_including_context": [len(early), len(late)],
        "fill_proof": "candle_proxy_only",
        "paper_approval": False,
        "live_approval": False,
        "market_receipts": dict(
            db.execute(
                "SELECT name, checksum FROM evidence WHERE name IN ('calibration_market','holdout_market')"
            )
        ),
    }
    compare(report, expected)
    compare(opportunities, {"calibration": dev, "holdout": test}, "opportunity_ledger")
    return {
        "state": "verified_offline",
        "selected": choice["selected"],
        "verdict": expected["holdout"]["verdict"],
        "paired_holdout": expected["holdout"]["cases"]["stress"]["immediate"]["paired"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state-dir", required=True, type=Path)
    args = p.parse_args()
    state = args.state_dir.resolve()
    report, opportunities = (
        json.loads((state / name).read_text(encoding="utf-8"))
        for name in ("latest.json", "opportunities.json")
    )
    with closing(
        sqlite3.connect((state / "study.sqlite3").as_uri() + "?mode=ro", uri=True)
    ) as db:
        result = verify(db, report, opportunities)
    print(canonical(result))


if __name__ == "__main__":
    main()
