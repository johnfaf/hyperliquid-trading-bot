#!/usr/bin/env python3
"""Prospective SPY selloff comparison. Reads market data; never submits orders."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from datetime import date, datetime, time, timedelta
from hashlib import sha256
import json
from math import fsum, isfinite
import os
from pathlib import Path
import sqlite3
import sys
from time import time_ns

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.capital_challenger_sources import CALENDAR, NY, Client, StockHistory, utc  # noqa: E402
from scripts.run_stock_orb_replay import publish  # noqa: E402
from src.backtest.capital_shadow_book import SLEEVE, STRESS_BPS, Outcome  # noqa: E402
from src.backtest.capital_stock import (  # noqa: E402
    ENTRY_OFFSET_MS, HOLD_SESSIONS, SPY_RECOVERY_RATIO, SPY_SELLOFF_RATIO, Quote, stock_trade,
)


RULE = "spy_selloff_forward_v1"
ARMS = ("buy_next_session", "wait_for_recovery")
MIN = 60_000
DELAY = 20 * MIN
GRACE = 90 * MIN
SCHEMA = """
CREATE TABLE IF NOT EXISTS protocol (id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
    seq INTEGER PRIMARY KEY, day TEXT NOT NULL UNIQUE, opens INTEGER NOT NULL, closes INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS daily (
    seq INTEGER PRIMARY KEY REFERENCES sessions(seq), received INTEGER NOT NULL, price REAL NOT NULL,
    previous_price REAL NOT NULL, action INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS decisions (
    seq INTEGER PRIMARY KEY REFERENCES daily(seq), issued INTEGER NOT NULL, state TEXT NOT NULL,
    immediate INTEGER, delayed INTEGER, exit_session INTEGER
);
CREATE TABLE IF NOT EXISTS recovery (
    seq INTEGER PRIMARY KEY REFERENCES decisions(seq), issued INTEGER NOT NULL, state TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS quotes (
    seq INTEGER PRIMARY KEY REFERENCES sessions(seq), received INTEGER NOT NULL, payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS results (
    seq INTEGER PRIMARY KEY REFERENCES decisions(seq), issued INTEGER NOT NULL, payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS input_errors (
    seq INTEGER NOT NULL REFERENCES sessions(seq), stage TEXT NOT NULL, last_error TEXT NOT NULL,
    PRIMARY KEY(seq,stage)
);
"""


def wall_ms():
    return time_ns() // 1_000_000


def local_date(at):
    return datetime.fromtimestamp(at / 1000, NY).date()


def ms(day, when):
    return int(datetime.combine(day, when, NY).timestamp() * 1000)


def source_hash():
    paths = ("scripts/run_spy_recovery_forward.py", "scripts/capital_challenger_sources.py",
             "scripts/run_stock_orb_replay.py", "src/backtest/capital_shadow_book.py", "src/backtest/capital_stock.py")
    return sha256(b"".join((ROOT / name).read_bytes() for name in paths)).hexdigest()


def get_calendar(feed, start, end):
    rows = feed.get(CALENDAR, {"start": start.isoformat(), "end": (end - timedelta(days=1)).isoformat()})
    sessions = []
    for row in sorted(rows, key=lambda r: r["date"]):
        day = date.fromisoformat(row["date"])
        op, cl = (time.fromisoformat(row[k]) for k in ("open", "close"))
        if (not start <= day < end or day.weekday() > 4 or op != time(9, 30)
                or cl.tzinfo is not None or not time(12) <= cl <= time(16)):
            raise ValueError("unverified regular exchange session")
        sessions.append((str(day), ms(day, op), ms(day, cl)))
    if len(sessions) != len({s[0] for s in sessions}):
        raise ValueError("duplicate session")
    return sessions


def pair_prices(feed, day, previous):
    begin, end = (datetime.combine(d, time(), NY) for d in (previous, day + timedelta(days=1)))
    raw, adjusted = (feed.bars(begin, end - timedelta(microseconds=1), mode, symbols=("SPY",))["SPY"]
                     for mode in ("raw", "all"))
    latest, prior, adjusted_latest, adjusted_prior = raw[day], raw[previous], adjusted[day], adjusted[previous]
    if not all(isfinite(v) and v > 0 for v in (latest, prior, adjusted_latest, adjusted_prior)):
        raise ValueError("invalid SPY observation")
    # Compare both adjustments from the same request date, before any future
    # distribution can rebase just one side of a mixed-vintage comparison.
    action = abs((adjusted_latest / latest) / (adjusted_prior / prior) - 1) > .0002
    return latest, prior, action


def connect(path):
    db = sqlite3.connect(path, timeout=5)
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript(SCHEMA)
    return db


def register(db, feed, now, days):
    if db.execute("SELECT 1 FROM protocol").fetchone() or not 45 <= days <= 120:
        raise ValueError("use a fresh ledger and a 45-120 calendar-day window")
    start = local_date(now) + timedelta(days=1)
    end = start + timedelta(days=days)
    calendar = get_calendar(feed, start - timedelta(days=14), end)
    past = [row for row in calendar if row[2] + DELAY <= now]
    future = [row for row in calendar if row[0] >= str(start)]
    if len(past) < 2 or len(future) < days // 2 or future[0][1] <= now:
        raise ValueError("incomplete past or future exchange schedule")
    last, prior = (date.fromisoformat(row[0]) for row in (past[-1], past[-2]))
    pair_prices(feed, last, prior)
    check_slot = past[-1][1] + ENTRY_OFFSET_MS
    quote = feed.quote("SPY", check_slot)
    if quote is None or not quote.valid(check_slot):
        raise ValueError("cannot verify historical SIP quote access")
    numbered = [(i, *row) for i, row in enumerate(calendar)]
    manifest = {
        "rule": RULE, "registered": utc(now), "start": str(start), "end": str(end),
        "source_sha256": source_hash(), "security": "SPY", "planned_sessions": len(future),
        "bootstrap_data_probe": str(last), "notional_usd": SLEEVE,
        "stress_roundtrip_bps": STRESS_BPS, "arms": ARMS, "paper_approval": False, "live_approval": False,
        "schedule_sha256": sha256(json.dumps(numbered, separators=(",", ":")).encode("utf-8")).hexdigest(),
    }
    with db:
        db.execute("INSERT INTO protocol VALUES(1,?)", (json.dumps(manifest, sort_keys=True),))
        db.executemany("INSERT INTO sessions VALUES(?,?,?,?)", numbered)
    return manifest


def lookup(db):
    row = db.execute("SELECT payload FROM protocol WHERE id=1").fetchone()
    if row is None:
        raise ValueError("forward protocol not registered")
    data = json.loads(row[0])
    calendar = db.execute("SELECT seq,day,opens,closes FROM sessions ORDER BY seq").fetchall()
    digest = sha256(json.dumps(calendar, separators=(",", ":")).encode("utf-8")).hexdigest()
    if data["rule"] != RULE or data["source_sha256"] != source_hash() or data["schedule_sha256"] != digest:
        raise ValueError("frozen source or schedule mismatch")
    return data


def reject(db, seq, stage, exc):
    with db:
        db.execute("INSERT OR REPLACE INTO input_errors VALUES(?,?,?)", (seq, stage, type(exc).__name__))


def assess_close(db, seq, issued, end):
    row = db.execute("SELECT price,previous_price,action FROM daily WHERE seq=?", (seq,)).fetchone()
    if row is None:
        return
    latest, prev, action = row
    prior_raw = db.execute("SELECT price FROM daily WHERE seq=?", (seq - 1,)).fetchone()
    changed = bool(prior_raw and abs(prior_raw[0] - prev) > .000001)
    filtered = bool(action or changed)
    delayed_plan = db.execute("""SELECT d.seq,s.opens,p.price
        FROM decisions d JOIN sessions s ON s.seq=d.delayed JOIN daily p ON p.seq=d.seq
        WHERE d.state='reserved' AND d.immediate=?""", (seq,)).fetchone()
    if delayed_plan is not None:
        signal, opens, reference = delayed_plan
        if issued < opens + ENTRY_OFFSET_MS:
            recovery = "unmeasured" if filtered else "enter" if latest >= SPY_RECOVERY_RATIO * reference else "skip"
            db.execute("INSERT OR IGNORE INTO recovery VALUES(?,?,?)", (signal, issued, recovery))
    if filtered or latest > SPY_SELLOFF_RATIO * prev:
        state = "unmeasured" if filtered else "no_signal"
        db.execute("INSERT OR IGNORE INTO decisions VALUES(?,?,?,NULL,NULL,NULL)", (seq, issued, state))
        return
    a, b, j = seq + 1, seq + 2, seq + 1 + HOLD_SESSIONS
    exit_day = db.execute("SELECT day FROM sessions WHERE seq=?", (j,)).fetchone()
    entry = db.execute("SELECT opens FROM sessions WHERE seq=?", (a,)).fetchone()
    occupancy = db.execute("SELECT 1 FROM decisions WHERE state='reserved' AND seq<? AND exit_session>? LIMIT 1",
                           (seq, seq)).fetchone()
    state = ("occupied" if occupancy else "window_end" if exit_day is None or exit_day[0] >= end
             else "unmeasured" if entry is None or issued >= entry[0] + ENTRY_OFFSET_MS else "reserved")
    db.execute("INSERT OR IGNORE INTO decisions VALUES(?,?,?,?,?,?)",
               (seq, issued, state, a if state == "reserved" else None,
                b if state == "reserved" else None, j if state == "reserved" else None))


def capture_close(db, feed, session, clock, end):
    seq, day, _, closes = session
    now = clock()
    if not closes + DELAY <= now <= closes + GRACE:
        return
    if db.execute("SELECT 1 FROM daily WHERE seq=?", (seq,)).fetchone():
        return
    previous = db.execute("SELECT day FROM sessions WHERE seq=?", (seq - 1,)).fetchone()
    if previous is None:
        return
    try:
        latest, prior, action = pair_prices(feed, date.fromisoformat(day), date.fromisoformat(previous[0]))
        received = clock()
        if not closes + DELAY <= received <= closes + GRACE:
            raise ValueError("daily observation arrived after the deadline")
        with db:
            db.execute("INSERT INTO daily VALUES(?,?,?,?,?)", (seq, received, latest, prior, action))
            assess_close(db, seq, received, end)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        reject(db, seq, "close", exc)


def capture_quote(db, feed, session, clock):
    seq, _, opens, _ = session
    target = opens + ENTRY_OFFSET_MS
    if not target + DELAY <= clock() <= target + GRACE:
        return
    if db.execute("SELECT 1 FROM quotes WHERE seq=?", (seq,)).fetchone():
        return
    intent = db.execute("""SELECT 1 FROM decisions d LEFT JOIN recovery r USING(seq)
        WHERE d.state='reserved' AND d.issued<? AND
        (d.immediate=? OR d.exit_session=? OR (d.delayed=? AND r.state='enter' AND r.issued<?))
        LIMIT 1""", (target, seq, seq, seq, target)).fetchone()
    if intent is None:
        return
    try:
        quote = feed.quote("SPY", target)
        received = clock()
        if quote is None or not quote.valid(target) or not target + DELAY <= received <= target + GRACE:
            raise ValueError("no valid SIP quote inside the frozen capture window")
        with db:
            db.execute("INSERT OR IGNORE INTO quotes VALUES(?,?,?)", (seq, received, json.dumps(asdict(quote))))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        reject(db, seq, "sip_quote", exc)


def finalize(db, now):
    open_slots = db.execute("""SELECT d.seq,d.immediate,d.delayed,d.exit_session,s.closes,r.state
        FROM decisions d JOIN sessions s ON s.seq=d.exit_session LEFT JOIN recovery r USING(seq)
        LEFT JOIN results o USING(seq) WHERE d.state='reserved' AND o.seq IS NULL ORDER BY d.seq""").fetchall()
    for seq, immediate, delayed, exit_session, closes, recovery in open_slots:
        rows = db.execute("SELECT seq,action FROM daily WHERE seq>? AND seq<=? ORDER BY seq",
                          (immediate, exit_session)).fetchall()
        if now < closes + DELAY or (len(rows) != HOLD_SESSIONS and now <= closes + GRACE):
            continue
        reason = ("corporate_action_or_close_missing" if len(rows) != HOLD_SESSIONS
                  else "corporate_action_cash_not_modeled" if any(r[1] for r in rows) else None)
        if reason:
            outcomes = {arm: Outcome("unmeasured", reason) for arm in ARMS}
        else:
            opens = dict(db.execute("SELECT seq,opens FROM sessions WHERE seq IN (?,?,?)",
                                    (immediate, delayed, exit_session)))
            slots = {k: v + ENTRY_OFFSET_MS for k, v in opens.items()}
            quotes = {slots[k]: Quote(**json.loads(q)) for k, q in db.execute(
                "SELECT seq,payload FROM quotes WHERE seq IN (?,?,?)", (immediate, delayed, exit_session))}
            def lookup_quote(_symbol, t):
                return quotes.get(t)

            outcomes = {
                ARMS[0]: stock_trade("SPY", slots[immediate], slots[exit_session], lookup_quote),
                ARMS[1]: (stock_trade("SPY", slots[delayed], slots[exit_session], lookup_quote) if recovery == "enter"
                          else Outcome("skip", "next_close_did_not_recover") if recovery == "skip"
                          else Outcome("unmeasured", "recovery_decision_missing")),
            }
        with db:
            db.execute("INSERT OR IGNORE INTO results VALUES(?,?,?)",
                       (seq, now, json.dumps({k: asdict(v) for k, v in outcomes.items()})))


def report(db, manifest, now):
    sessions_due = db.execute("SELECT count(*) FROM sessions WHERE day>=? AND closes+?<?",
                              (manifest["start"], GRACE, now)).fetchone()[0]
    observed_due = db.execute("""SELECT count(*) FROM daily d JOIN sessions s USING(seq)
        WHERE s.closes+?<?""", (GRACE, now)).fetchone()[0]
    counts = dict(db.execute("SELECT state,count(*) FROM decisions GROUP BY state"))
    completed = [{arm: Outcome(**v) for arm, v in json.loads(row[0]).items()}
                 for row in db.execute("SELECT payload FROM results ORDER BY seq")]
    paired = [r for r in completed if all(o.value(True) is not None for o in r.values())]
    arms = {}
    for arm in ARMS:
        values = [r[arm].value(True) for r in paired]
        total = fsum(values) if values else None
        arms[arm] = {"fills": sum(r[arm].state == "filled" for r in paired), "stress_net": total,
                     "without_best": total - max(0., max(values)) if values else None}
    return {
        "protocol": manifest, "observed": utc(now), "state": ("Window closed" if local_date(now).isoformat() >= manifest["end"]
            else "Observing" if counts else "Awaiting first session"),
        "sessions_due": sessions_due, "missing_close_receipts": sessions_due - observed_due,
        "decisions": counts, "outcomes_final": len(completed), "paired": len(paired),
        "unpaired": len(completed) - len(paired), "arm_results": arms, "cash": 0.0,
        "unmeasured_reasons": dict(Counter(o.reason for r in completed for o in r.values() if o.state == "unmeasured")),
        "input_errors": dict(db.execute("SELECT stage,count(*) FROM input_errors GROUP BY stage")),
        "live_approval": False, "paper_approval": False,
    }


def tick(db, feed, state, manifest, clock=wall_ms):
    day = local_date(clock()).isoformat()
    if manifest["start"] <= day < manifest["end"]:
        row = db.execute("SELECT seq,day,opens,closes FROM sessions WHERE day=?", (day,)).fetchone()
        if row:
            capture_quote(db, feed, row, clock)
            capture_close(db, feed, row, clock, manifest["end"])
    finalize(db, clock())
    snapshot = report(db, manifest, clock())
    publish(state / "latest.json", snapshot)
    if snapshot["state"] == "Window closed":
        (state / "finished").touch(exist_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", required=True, type=Path)
    p.add_argument("--register", type=int, metavar="DAYS")
    args = p.parse_args()
    if os.getenv("STOCK_PAPER_SEND_ORDERS") != "false":
        p.error("the dedicated shadow-only stock environment is required")
    feed = StockHistory(Client(), os.getenv("STOCK_PAPER_KEY"), os.getenv("STOCK_PAPER_SECRET"))
    state = args.state.resolve(strict=True)
    if args.register is None and not (state / "forward.db").is_file():
        p.error("register the SPY trial before collecting")
    with closing(connect(state / "forward.db")) as db:
        if args.register is not None:
            manifest = register(db, feed, wall_ms(), args.register)
            publish(state / "latest.json", report(db, manifest, wall_ms()))
            print(json.dumps(manifest), flush=True)
        else:
            tick(db, feed, state, lookup(db))


if __name__ == "__main__":
    main()
