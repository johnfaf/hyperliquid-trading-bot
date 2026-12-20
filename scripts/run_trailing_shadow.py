"""Isolated BTC forward recorder. Only public USD-M GETs; no account or order access."""
from argparse import ArgumentParser
from contextlib import closing
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
import sqlite3
from time import time_ns
from urllib.parse import urlencode
from urllib.request import urlopen

from src.backtest.exit_protection import (
    CAPITAL, DAY, STEP, WEEK, Trail, advance, compare, scale, schedule_exit, settlements, signal, utc,
)
from src.backtest.lower_turnover import Candle

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ("scripts/run_trailing_shadow.py", "src/__init__.py", "src/backtest/__init__.py",
          "src/signals/__init__.py", "src/signals/flow_absorption.py",
          *("src/backtest/" + module + ".py" for module in (
              "exit_protection", "btc_risk_exits", "direction_pair", "lower_turnover", "entry_validation",
              "candle_entry_replay", "candle_exit_replay", "pressure_shadow", "momentum_short_costs",
              "paper_execution_cost", "btc_reclaim")))
ARMS = ("direction", "trail", "half_trail")
WEEKS = 52
MONDAY = 4 * DAY  # Unix epoch was a Thursday.
SCHEMA = """
CREATE TABLE pin(digest TEXT PRIMARY KEY);
CREATE TABLE log(week INTEGER, t INTEGER, payload TEXT, committed INTEGER, PRIMARY KEY(week,t));
"""


def now():
    return time_ns() // 1_000_000


def encode(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":"))


def registration(revision, at):
    if not re.fullmatch("[0-9a-f]{40}", revision) or at <= 0:
        raise ValueError("invalid registration")
    start = MONDAY + ((at + STEP - MONDAY) // WEEK + 1) * WEEK
    return {"id": "btc-trailing-forward-v1", "registered": at, "release": revision,
            "source": {key: sha256((ROOT / key).read_bytes()).hexdigest() for key in SOURCE},
            "start": start, "end": start + WEEKS * WEEK, "initial": CAPITAL, "arms": list(ARMS),
            "feed": "Binance BTCUSDT USD-M public 1d and 5m; signed funding",
            "overhead": 240, "orders_enabled": False, "paper_approved": False, "live_approved": False}


def register(state):
    reg = registration(ROOT.name, now())
    raw = (encode(reg) + "\n").encode()
    pin = sha256(raw).hexdigest()
    state.mkdir(mode=0o700, exist_ok=False)
    (state / "records").mkdir()
    with closing(sqlite3.connect(state / "records/shadow.db")) as db, db:
        db.executescript(SCHEMA)
        db.execute("INSERT INTO pin VALUES (?)", (pin,))
    with (state / "registration.json").open("xb") as fp:
        fp.write(raw)
    return {"sha256": pin, "start": utc(reg["start"]), "end": utc(reg["end"])}


def fetch(endpoint, start, stop, limit, **params):
    query = urlencode(dict(symbol="BTCUSDT", startTime=start, endTime=stop - 1, limit=limit, **params))
    with urlopen("https://fapi.binance.com/fapi/v1/" + endpoint + "?" + query, timeout=10) as response:
        raw = response.read(100_001)
    rows = json.loads(raw)
    if len(raw) > 100_000 or not isinstance(rows, list) or len(rows) != limit:
        raise ValueError("incomplete market response")
    return rows


def candles(t, step, count):
    left = t - step * count
    rows = fetch("klines", left, t, count, interval="1d" if step == DAY else "5m")
    bars = []
    for expected, row in zip(range(left, t, step), rows, strict=True):
        bar = Candle(*map(float, row[1:5]))
        if (row[0] != expected or row[6] != expected + step - 1 or not all(map(isfinite, bar))
                or not 0 < bar.low <= min(bar.open, bar.close) <= max(bar.open, bar.close) <= bar.high):
            raise ValueError("unexpected candle")
        bars.append(bar)
    return bars


def funding(w):
    grid = list(settlements("BTC", w, w + WEEK - STEP))
    rows = fetch("fundingRate", w + STEP, w + WEEK, len(grid))
    values = {}
    for t, row in zip(grid, rows, strict=True):
        rate = float(row["fundingRate"])
        if (row["symbol"] != "BTCUSDT" or not t <= row["fundingTime"] < t + 60000
                or not isfinite(rate) or abs(rate) > .1):
            raise ValueError("unexpected settlement")
        values[t] = rate
    return values


def decision(w, bars):
    tape = {w - (30 - i) * DAY - STEP: Candle(*bar) for i, bar in enumerate(bars)}
    if len(tape) != 31:
        raise ValueError("incomplete decision")
    return signal(tape, w, "BTC")


def store(db, w, t, payload):
    # A crash before the commit receipt counts as missing, never as a timely decision.
    with db:
        db.execute("INSERT INTO log VALUES (?,?,?,NULL)", (w, t, encode(payload)))
    committed = now()
    with db:
        db.execute("UPDATE log SET committed=? WHERE week=? AND t=?", (committed, w, t))


def row_at(db, w, t):
    row = db.execute("SELECT payload,committed FROM log WHERE week=? AND t=?", (w, t)).fetchone()
    if not row or row[1] is None or not t <= row[1] < t + STEP:
        return None
    return json.loads(row[0])


def capture(db, w, t):
    if t == w + STEP or db.execute("SELECT 1 FROM log WHERE week=? AND t=?", (w, t)).fetchone():
        return
    if t == w:
        bars = candles(w, DAY, 31)
        p = decision(w, bars)
        store(db, w, t, {"days": bars, "position": p})
        return
    event = row_at(db, w, w)
    if not event or not event["position"]:
        return
    p = decision(w, event["days"])
    if t == w + 2 * STEP:
        state, exit_at = Trail(), p.exit
        bar, = candles(t, STEP, 1)
        anchor = bar.open
    else:
        previous = row_at(db, w, t - STEP)
        if not previous:
            return  # A missed observation invalidates the week. Never backfill.
        state, exit_at = Trail(*previous["state"]), previous["exit"]
        anchor = previous["anchor"]
        bar, = candles(t, STEP, 1)
    if exit_at == p.exit and t + STEP < p.exit:
        state, reason = advance(state, bar, p.weights["BTC"], anchor, scale(p, anchor), 1., False)
        if reason:
            exit_at = t + STEP
    payload = {"bar": bar, "anchor": anchor, "state": state, "exit": exit_at}
    if t == w + WEEK:
        payload["rates"] = funding(w)
    store(db, w, t, payload)


def tick(db, reg, instant):
    t = instant // STEP * STEP
    if not reg["start"] <= t <= reg["end"]:
        return
    w = reg["start"] + (t - reg["start"]) // WEEK * WEEK
    if w < reg["end"]:
        capture(db, w, t)
    if t == w and w > reg["start"]:
        capture(db, w - WEEK, t)


def coverage(db, reg, instant):
    stats = {"due": 0, "timely": 0, "missing": 0, "unmeasured_weeks": 0, "active": 0, "completed": 0}
    for w in range(reg["start"], min(instant + 1, reg["end"]), WEEK):
        stats["due"] += 1
        event = row_at(db, w, w)
        if not event:
            stats["missing"] += instant >= w + STEP
            continue
        stats["timely"] += 1
        if not event["position"]:
            continue
        last = db.execute("SELECT MAX(t) FROM log WHERE week=? AND committed>=t AND committed<t+?",
                          (w, STEP)).fetchone()[0]
        if last == w + WEEK:
            stats["completed"] += 1
        elif instant >= max(w + 3 * STEP, last + 2 * STEP):
            stats["unmeasured_weeks"] += 1
        else:
            stats["active"] += 1
    return {**stats, "start": utc(reg["start"]), "end": utc(reg["end"]), "orders_enabled": False,
            "sealed": instant < reg["end"] + STEP}


def final(db, reg, instant):
    stats = coverage(db, reg, instant)
    if stats["sealed"]:
        raise ValueError("outcomes sealed")
    tape, rates = {}, {}
    plans = {k: [] for k in ARMS}
    for w in range(reg["start"], reg["end"], WEEK):
        event = row_at(db, w, w)
        if not event:
            continue
        p = decision(w, event["days"])
        if encode(p) != encode(event["position"]):
            raise ValueError("decision mismatch")
        if p is None or not row_at(db, w, w + WEEK):
            continue
        for t in range(w + 2 * STEP, w + WEEK + STEP, STEP):
            row = row_at(db, w, t)
            if not row:
                raise ValueError("non-contiguous capture")
            tape[t - STEP] = Candle(*row["bar"])
        rates.update({int(u): r for u, r in row["rates"].items()})
        for arm in ARMS:
            plan = schedule_exit(p, tape, arm)
            if arm != "direction" and plan.position.exit != row["exit"]:
                raise ValueError("forward exit mismatch")
            plans[arm].append(plan)
    complete = not stats["missing"] and not stats["unmeasured_weeks"]
    return {"coverage": stats, "complete": complete, "live_approved": False, "paper_approved": False,
            "results": {arm: compare(items, tape, rates, "BTC", reg["overhead"])
                        for arm, items in plans.items()} if complete else None}


def run(state, action):
    if action == "register":
        return register(state)
    raw = (state / "registration.json").read_bytes()
    reg = json.loads(raw)
    if reg != registration(ROOT.name, reg["registered"]):
        raise ValueError("source or registration mismatch")
    path = state / "records/shadow.db"
    mode = "rw" if action == "tick" else "ro"
    with closing(sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True)) as db:
        if db.execute("SELECT digest FROM pin").fetchall() != [(sha256(raw).hexdigest(),)]:
            raise ValueError("ledger pin mismatch")
        instant = now()
        if action == "tick":
            tick(db, reg, instant)
            if instant >= reg["end"] + STEP:
                result = final(db, reg, instant)
                tmp = state / "records/final.tmp"
                tmp.write_text(encode(result), encoding="ascii")
                tmp.replace(state / "records/final.json")
        if action == "final":
            return final(db, reg, instant)
        return coverage(db, reg, instant)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "status", "tick", "final"))
    parser.add_argument("--state", required=True, type=Path)
    args = parser.parse_args()
    print(encode(run(args.state.resolve(), args.action)))
