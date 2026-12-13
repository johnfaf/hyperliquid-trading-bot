"""Prospective BTC sell pressure + passive entry. Local read-only quote feed, no network or orders."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import time

from src.backtest.momentum_short_costs import (
    DAY, DELAY, DROP_BPS, FEE_BPS, Frame, HORIZON, HOUR, MAKER_FEE, MINUTE,
    SLIPPAGE_BPS, SLOT_MS, TTL, available_at, passive_qty,
)
from src.backtest.pressure_shadow import CAPITAL, MINUTES, OBSERVED, account, balances, decide, grid, settle, utc

ROOT = Path(__file__).resolve().parents[1]
FILES = ("scripts/run_pressure_forward.py", "src/__init__.py", "src/backtest/__init__.py",
         "src/backtest/pressure_shadow.py", "src/backtest/momentum_short_costs.py",
         "src/backtest/paper_execution_cost.py", "src/backtest/btc_reclaim.py",
         "src/backtest/candle_entry_replay.py", "src/backtest/candle_exit_replay.py",
         "src/signals/__init__.py", "src/signals/flow_absorption.py")
SCHEMA = """
CREATE TABLE registration (digest TEXT PRIMARY KEY);
CREATE TABLE decisions (t INTEGER PRIMARY KEY, observed INTEGER, payload TEXT);
CREATE TABLE receipts (t INTEGER PRIMARY KEY, committed INTEGER);
CREATE TABLE outcomes (t INTEGER PRIMARY KEY, assessed INTEGER, payload TEXT);
"""
LEAD = 3_000
SETTLE_AFTER = HORIZON + 2 * SLOT_MS + 2_000


def clock():
    return time.time_ns() // 1_000_000


def encode(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))


def plan(revision, now):
    if not re.fullmatch("[a-f0-9]{40}", revision) or type(now) is not int or now <= 0:
        raise ValueError("invalid forward registration")
    start = next(grid(now + 2 * MINUTE, now + HOUR))
    return {"protocol": "btc-pressure-passive-1x-v1", "release": revision,
            "source": {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
            "registered_ms": now, "start_ms": start, "end_ms": start + 60 * DAY,
            "utc_minutes": list(MINUTES), "drop_bps": DROP_BPS, "confirmation_bps": 2,
            "sell_share": .60, "max_spread_bps": 1, "through_bps": 1, "ttl_ms": TTL,
            "delay_ms": DELAY, "exit_ms": HORIZON, "initial_usd": CAPITAL, "sizing": "1x net equity",
            "maker_bps": MAKER_FEE, "taker_bps": FEE_BPS, "exit_impact_bps": SLIPPAGE_BPS,
            "primary": "stress", "control": "cash", "live_approved": False, "paper_approved": False}


def register(state, revision, now):
    value = plan(revision, now)
    raw = (encode(value) + "\n").encode("ascii")
    digest = sha256(raw).hexdigest()
    state.mkdir(mode=0o700, exist_ok=False)
    (state / "registration.json").write_bytes(raw)
    with closing(sqlite3.connect(state / "shadow.db")) as db, db:
        db.executescript(SCHEMA)
        db.execute("INSERT INTO registration VALUES(?)", (digest,))
    return digest


def verify(state, db, now):
    raw = (state / "registration.json").read_bytes()
    info = json.loads(raw)
    digest = sha256(raw).hexdigest()
    if (db.execute("SELECT digest FROM registration").fetchall() != [(digest,)]
            or info["registered_ms"] > now or info != plan(info["release"], info["registered_ms"])):
        raise ValueError("forward registration, clock or source mismatch")
    return info


def frames(feed, wanted):
    marks = ",".join("?" for _ in wanted)
    return [row for row in feed.execute(f"""SELECT at,session,bid,ask,bid_usd,ask_usd,
        book_venue_ms,book_received_ms,buy,sell FROM frames WHERE coin='BTC' AND state='ready'
        AND at IN ({marks}) ORDER BY at""", wanted) if None not in row]


def lookup(rows):
    return {row[0]: Frame(*row) for row in rows}.get


def record(db, feed, t, now, equity, timer):
    target = t + DELAY
    rows = []
    choice = {"state": "missed_deadline"}
    if target - LEAD <= now < target:
        end = available_at(target)
        rows = frames(feed, [available_at(t) - HORIZON, *range(available_at(t), end + 1, SLOT_MS)])
        choice = decide(lookup(rows), t)
        if choice["state"] == "post":
            choice["quantity"] = {k: passive_qty(choice["limit"], max(0., v)) for k, v in equity.items()}
    payload = encode({"choice": choice, "equity": equity, "frames": rows})
    with db:
        db.execute("INSERT INTO decisions VALUES(?,?,?)", (t, now, payload))
    # A crash or slow commit cannot be credited retroactively as a timely post.
    committed = timer()
    if now <= committed < target:
        with db:
            db.execute("INSERT INTO receipts VALUES(?,?)", (t, committed))


def assess(db, feed, t, now, decision, committed):
    choice = decision["choice"] if committed else {"state": "missed_deadline"}
    rows = []
    if choice["state"] == "post":
        target = t + DELAY
        rows = frames(feed, [*range(target + SLOT_MS, target + TTL + 1, SLOT_MS),
                             t + HORIZON + SLOT_MS, t + HORIZON + 2 * SLOT_MS])
    book = lookup(decision["frames"] + rows)
    equity = decision["equity"]
    results = {m: settle(book, t, choice, e, m) for m, e in equity.items()}
    after = {m: e + results[m].get("net", 0.) for m, e in equity.items()}
    with db:
        db.execute("INSERT INTO outcomes VALUES(?,?,?)", (t, now, encode({
            "results": results, "equity": after, "frames": rows})))
    return after


def tick(db, feed, info, timer=clock):
    now = timer()
    last = db.execute("SELECT t,payload FROM outcomes ORDER BY t DESC LIMIT 1").fetchone()
    start = last[0] + 1 if last else info["start_ms"]
    equity = json.loads(last[1])["equity"] if last else balances()
    for t in grid(start, info["end_ms"]):
        if now < t + DELAY - LEAD:
            break
        if not db.execute("SELECT 1 FROM decisions WHERE t=?", (t,)).fetchone():
            record(db, feed, t, timer(), equity, timer)
        if now < t + SETTLE_AFTER:
            break
        raw, committed = db.execute("""SELECT payload,committed FROM decisions
            LEFT JOIN receipts USING(t) WHERE t=?""", (t,)).fetchone()
        decision = json.loads(raw)
        if decision["equity"] != equity:
            raise ValueError("broken shadow equity chain")
        equity = assess(db, feed, t, now, decision, committed)


def status(db, info, now):
    observed, timely, settled = (db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                                 for table in ("decisions", "receipts", "outcomes"))
    pending = db.execute("SELECT max(t) FROM decisions").fetchone()[0]
    slots = list(grid(info["start_ms"], info["end_ms"]))
    next_t = next((t for t in slots if pending is None or t > pending), None)
    counts = Counter(json.loads(raw)["choice"]["state"] for (raw,) in db.execute(
        "SELECT payload FROM decisions JOIN receipts USING(t)"))
    gaps = Counter()
    for (raw,) in db.execute("SELECT payload FROM outcomes"):
        reason = json.loads(raw)["results"][info["primary"]]["state"]
        if reason not in OBSERVED:
            gaps[reason] += 1
    return {"protocol": info["protocol"], "start": utc(info["start_ms"]), "end": utc(info["end_ms"]),
            "total_slots": len(slots), "due": sum(t + DELAY <= now for t in slots), "recorded": observed,
            "timely": timely, "missed": observed - timely, "settled": settled, "decisions": dict(counts),
            "coverage_gaps": dict(gaps), "next_check": utc(next_t + DELAY - 2000) if next_t else None,
            "orders_enabled": False}


def finalize(db, info, now):
    if now < info["end_ms"]:
        raise ValueError("forward results sealed until end of window")
    rows = [(t, json.loads(raw)["results"]) for t, raw in db.execute("SELECT t,payload FROM outcomes ORDER BY t")]
    if [t for t, _ in rows] != list(grid(info["start_ms"], info["end_ms"])):
        raise ValueError("unsettled slots")
    return {"registration": info, "coverage": status(db, info, now), "cash": CAPITAL,
            "measured": {m: account((t, result[m]) for t, result in rows) for m in SLIPPAGE_BPS}}


def connect(path, mode="ro"):
    return sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=" + mode, uri=True, timeout=1)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "tick", "status", "final"))
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--quotes", type=Path)
    args = parser.parse_args()
    if args.action == "register":
        print(register(args.state, ROOT.name, clock()))
        return
    write = args.action == "tick"
    with closing(connect(args.state / "shadow.db", "rw" if write else "ro")) as db:
        info = verify(args.state, db, clock())
        if ROOT.name != info["release"]:
            raise ValueError("wrong release path")
        if write:
            if not args.quotes:
                parser.error("tick requires --quotes")
            with closing(connect(args.quotes)) as feed:
                feed.execute("PRAGMA query_only=ON")
                tick(db, feed, info)
                latest = feed.execute("SELECT MAX(at) FROM frames WHERE coin='BTC' AND state='ready' AND at<=?",
                                      (clock(),)).fetchone()[0]
                print("Last ready BTC frame:", utc(latest) if latest else "none")
            if clock() >= info["end_ms"]:
                report = finalize(db, info, clock())
                tmp = args.state / "final.tmp"
                tmp.write_text(encode(report) + "\n", encoding="ascii")
                tmp.replace(args.state / "final.json")
        summary = finalize if args.action == "final" else status
        print(encode(summary(db, info, clock())))


if __name__ == "__main__":
    main()
