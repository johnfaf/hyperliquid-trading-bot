#!/usr/bin/env python3
"""Credential-free, append-only BTC shadow observation on the VPS."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
import sqlite3
import sys
from time import time_ns

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.capital_challenger_sources import Client, funding_values, quote_frames, spot_series, utc  # noqa: E402
from scripts.run_stock_orb_replay import publish  # noqa: E402
from src.backtest.capital_crypto import (  # noqa: E402
    DAY, HOUR, MIN, QUOTE_BUDGET, SPOT_STEP, Series, continuation_side, fade_setup, market_motion, trade,
)
from src.backtest.capital_shadow_book import Outcome, SLEEVE, STRESS_BPS  # noqa: E402
from src.trading.paper_funding import FundingLedger  # noqa: E402


RULE = "btc_perp_spot_forward_v1"
LANES = {"dislocation": ("raw_fade", "confirmed_fade"), "continuation": ("follow", "fade_same_move")}
MAX_DECISION_LAG = 40_000
ENTRY_DELAY = 1_000
SETTLE_GRACE = 15 * MIN
SCHEMA = """
CREATE TABLE IF NOT EXISTS manifest (id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS spot (
    venue INTEGER NOT NULL, slot INTEGER NOT NULL, received INTEGER NOT NULL, price REAL NOT NULL,
    PRIMARY KEY(venue,slot), CHECK(received<slot)
);
CREATE TABLE IF NOT EXISTS interest (received INTEGER PRIMARY KEY, value REAL NOT NULL);
CREATE TABLE IF NOT EXISTS input_errors (
    at INTEGER NOT NULL, source TEXT NOT NULL, reason TEXT NOT NULL, PRIMARY KEY(at,source)
);
CREATE TABLE IF NOT EXISTS decisions (
    lane TEXT NOT NULL, at INTEGER NOT NULL, issued INTEGER NOT NULL, status TEXT NOT NULL,
    release_at INTEGER, directions TEXT NOT NULL, evidence TEXT NOT NULL,
    PRIMARY KEY(lane,at), CHECK(at<=issued AND issued<=at+40000)
);
CREATE TABLE IF NOT EXISTS outcomes (
    lane TEXT NOT NULL, at INTEGER NOT NULL, scored INTEGER NOT NULL, evidence TEXT NOT NULL,
    PRIMARY KEY(lane,at), FOREIGN KEY(lane,at) REFERENCES decisions(lane,at)
);
"""


def wall_ms():
    return time_ns() // 1_000_000


def source_hash():
    paths = ("scripts/run_capital_forward.py", "scripts/capital_challenger_sources.py",
             "src/backtest/capital_crypto.py", "src/backtest/capital_shadow_book.py", "src/trading/paper_funding.py")
    return sha256(b"".join((ROOT / name).read_bytes() for name in paths)).hexdigest()


def trial_manifest(now, count_days):
    start = ((now + SPOT_STEP - 1) // SPOT_STEP) * SPOT_STEP + MIN
    return {
        "rule": RULE, "registered_ms": now, "start": start, "end": start + count_days * DAY,
        "source_sha256": source_hash(), "days": count_days, "paper_approval": False,
        "live_approval": False, "notional_usd": SLEEVE, "stress_roundtrip_bps": STRESS_BPS,
        "settlement": "published Hyperliquid rate and prospectively sampled Hyperliquid oracle only",
        "arms": LANES,
    }


def connect(path):
    db = sqlite3.connect(path, timeout=5)
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript(SCHEMA)
    return db


def lookup_manifest(db):
    row = db.execute("SELECT payload FROM manifest WHERE id=1").fetchone()
    if row is None:
        raise ValueError("register the trial before collecting data")
    data = json.loads(row[0])
    if data["rule"] != RULE or data["source_sha256"] != source_hash():
        raise ValueError("recorded protocol differs; use the original release")
    return data


def register(db, now, days):
    if not 7 <= days <= 90:
        raise ValueError("use a forward window between 7 and 90 days")
    definition = trial_manifest(now, days)
    with db:
        db.execute("INSERT INTO manifest VALUES(1,?)", (json.dumps(definition, sort_keys=True),))
    return definition


def problem(db, at, source, error):
    with db:
        db.execute("INSERT OR IGNORE INTO input_errors VALUES(?,?,?)",
                   (at, source, type(error).__name__))


def collect_context(db, fund_path, client, at, clock):
    try:
        oi, oracle = client.btc_context()
        received = clock()
        with db:
            db.execute("INSERT OR IGNORE INTO interest VALUES(?,?)", (received, oi))
        # The ledger accepts only samples immediately before the next hourly boundary.
        FundingLedger(fund_path).record(observed_ms=received, oracle_prices={"BTC": oracle})
    except (OSError, ValueError, TypeError, KeyError) as exc:
        problem(db, at, "hyperliquid_context", exc)


def collect_inputs(db, fund_path, client, at, clock):
    slot = at // SPOT_STEP * SPOT_STEP + MIN
    if at < slot:
        for venue in range(2):
            if db.execute("SELECT 1 FROM spot WHERE venue=? AND slot=?", (venue, slot)).fetchone():
                continue
            try:
                price = spot_series(client, venue, slot - MIN - SPOT_STEP, slot - MIN)[slot]
                received = clock()
                if received >= slot:
                    raise ValueError("spot candle arrived after the decision cutoff")
                with db:
                    db.execute("INSERT OR IGNORE INTO spot VALUES(?,?,?,?)", (venue, slot, received, price))
            except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
                problem(db, at, f"spot_{venue}", exc)
    collect_context(db, fund_path, client, at, clock)


def settle_funding(db, fund_path, client, at, clock):
    hour = at // HOUR * HOUR
    try:
        rows = client.funding(hour, hour + HOUR)
        rates = [row for row in rows if row.get("coin") == "BTC" and hour <= row["time"] <= hour + 30_000]
        if not rates:
            raise ValueError("settled funding not ready")
        FundingLedger(fund_path).record(observed_ms=clock(), rates=rates)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        problem(db, at, "hyperliquid_funding", exc)


def record_decisions(db, at, frames, clock):
    sources = tuple({s: p for s, p in db.execute(
        "SELECT slot,price FROM spot WHERE venue=? AND slot IN (?,?) AND received<slot", (venue, at, at - 15 * MIN))}
        for venue in range(2))
    motion = market_motion(frames, *sources, at)
    series = Series(dict(db.execute("SELECT received,value FROM interest WHERE received BETWEEN ? AND ?",
                                    (at - 135 * MIN, at))))
    current_oi, prior_oi = series.before(at, 75 * MIN), series.before(at - HOUR, 75 * MIN)
    evidence = {
        "motion": asdict(motion) if motion else None,
        "spot_available": [sorted(source) for source in sources],
        "current_oi": current_oi, "prior_oi": prior_oi,
    }
    issued = clock()
    if not at <= issued <= at + MAX_DECISION_LAG:
        return
    with db:
        for lane in LANES:
            if not motion:
                status, directions = "unmeasured", {}
            elif lane == "dislocation":
                side, confirmed = fade_setup(motion, current_oi, prior_oi)
                status = "signal" if side else "no_signal"
                directions = {"raw_fade": side, "confirmed_fade": side if confirmed else
                              0 if confirmed is False else None}
            else:
                side = continuation_side(motion)
                status = "signal" if side else "no_signal"
                directions = {"follow": side, "fade_same_move": -side}
            occupied = db.execute("SELECT 1 FROM decisions WHERE lane=? AND at<? AND release_at>? LIMIT 1",
                                  (lane, at, at)).fetchone()
            if status == "signal" and occupied:
                status = "occupied"
            release = issued + HOUR + QUOTE_BUDGET if status == "signal" else None
            db.execute("INSERT OR IGNORE INTO decisions VALUES(?,?,?,?,?,?,?)",
                       (lane, at, issued, status, release, json.dumps(directions), json.dumps(evidence)))


def finalize(db, now, books, costs):
    rows = db.execute("""SELECT d.lane,d.at,d.issued,d.directions FROM decisions d
        LEFT JOIN outcomes o USING(lane,at) WHERE d.status='signal' AND d.release_at<=? AND o.at IS NULL
        ORDER BY d.at,d.lane""", (now,)).fetchall()
    for lane, at, issued, directions in rows:
        exit_at = issued + HOUR
        frames = books(issued + ENTRY_DELAY, exit_at + QUOTE_BUDGET + 1)
        entry, exit_ = frames.after(issued + ENTRY_DELAY, QUOTE_BUDGET), frames.after(exit_at, QUOTE_BUDGET)
        funding = costs(issued, now)
        arms = {
            arm: (trade(entry, exit_, side, funding) if side else
                  Outcome("skip", "policy_abstained") if side == 0 else Outcome("unmeasured", "open_interest_unavailable"))
            for arm, side in json.loads(directions).items()
        }
        if now < exit_at + SETTLE_GRACE and any(o.reason == "settled_funding_unavailable" for o in arms.values()):
            continue
        with db:
            db.execute("INSERT OR IGNORE INTO outcomes VALUES(?,?,?,?)",
                       (lane, at, now, json.dumps({arm: asdict(o) for arm, o in arms.items()})))


def summarize(db, manifest, now):
    lanes = {}
    last_slot = min(now - MAX_DECISION_LAG, manifest["end"] - 1)
    expected = max(0, (last_slot - manifest["start"]) // SPOT_STEP + 1)
    for lane, arms in LANES.items():
        counts = dict(db.execute("SELECT status,count(*) FROM decisions WHERE lane=? AND at<=? GROUP BY status",
                                 (lane, last_slot)))
        closed = [dict((k, Outcome(**v)) for k, v in json.loads(row[0]).items())
                  for row in db.execute("SELECT evidence FROM outcomes WHERE lane=? ORDER BY at", (lane,))]
        paired = [row for row in closed if all(o.value(True) is not None for o in row.values())]
        lanes[lane] = {
            "decision_states": counts, "missed_slots": expected - sum(counts.values()),
            "settled": len(closed), "paired": len(paired), "unpaired": len(closed) - len(paired),
            "unresolved_reasons": dict(Counter(o.reason for row in closed for o in row.values() if o.state == "unmeasured")),
            "arm_results": {
                arm: {"fills": sum(row[arm].state == "filled" for row in paired),
                      "net_stressed": fsum(row[arm].value(True) for row in paired) if paired else None}
                for arm in arms
            },
            "cash": 0.0,
        }
    return {
        "state": "Collecting" if now < manifest["end"] else "Settling" if now < manifest["end"] + HOUR + SETTLE_GRACE else "Window ended",
        "rule": RULE, "registered": utc(manifest["registered_ms"]), "start": utc(manifest["start"]),
        "end": utc(manifest["end"]), "observed": utc(now), "expected_due_slots": expected, "lanes": lanes,
        "spot_receipts": dict(db.execute("SELECT venue,count(*) FROM spot GROUP BY venue")),
        "interest_receipts": db.execute("SELECT count(*) FROM interest").fetchone()[0],
        "input_errors": dict(db.execute("SELECT source,count(*) FROM input_errors GROUP BY source")),
        "paper_approval": False, "live_approval": False,
    }


def tick(db, state, manifest, quotes, client, clock=wall_ms):
    at = clock()
    start, end = manifest["start"], manifest["end"]
    minute = at // MIN % 60
    if start - HOUR <= at < end and minute % 5 == 0:
        collect_inputs(db, state / "strict-funding.db", client, at, clock)
    elif start - HOUR <= at < end + HOUR and minute == 59:
        collect_context(db, state / "strict-funding.db", client, at, clock)
    if start - MIN <= at < end + HOUR + SETTLE_GRACE and minute in (2, 7):
        settle_funding(db, state / "strict-funding.db", client, at, clock)
    slot = at // MIN * MIN
    if start <= slot < end and minute % 5 == 1 and at <= slot + MAX_DECISION_LAG:
        frames = quote_frames(quotes, slot - 16 * MIN, slot + 1)
        record_decisions(db, slot, frames, clock)
    cost_file = state / "strict-funding.db"
    finalize(db, clock(), lambda a, b: quote_frames(quotes, a, b),
             lambda a, b: funding_values(cost_file, a, b + 1) if cost_file.is_file() else {})
    report = summarize(db, manifest, clock())
    publish(state / "latest.json", report)
    if report["state"] == "Window ended":
        (state / "finished").touch(exist_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--quotes-db", type=Path, default=Path("/var/lib/hyperliquid-absorption/data/flow.sqlite3"))
    p.add_argument("--register", type=int, metavar="DAYS")
    args = p.parse_args()
    state = args.state.resolve(strict=True)
    if args.register is None and not (state / "forward.db").is_file():
        p.error("the forward trial must be registered first")
    with closing(connect(state / "forward.db")) as db:
        if args.register is not None:
            manifest = register(db, wall_ms(), args.register)
            publish(state / "latest.json", summarize(db, manifest, wall_ms()))
            print(json.dumps(manifest), flush=True)
        else:
            tick(db, state, lookup_manifest(db), args.quotes_db, Client())


if __name__ == "__main__":
    main()
