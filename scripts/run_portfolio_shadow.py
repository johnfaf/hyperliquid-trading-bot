"""Prospective shared-capital study: public USD-M observations, never orders."""
from argparse import ArgumentParser
from contextlib import closing
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlencode
from urllib.request import urlopen

from scripts.run_trailing_shadow import MONDAY, SOURCE, WEEKS, encode, now
from src.backtest.exit_protection import BLOCK, CAPITAL, DAY, STEP, WEEK, settlements, utc
from src.backtest.lower_turnover import Candle
from src.backtest.shared_portfolio import (
    MONTHLY, POLICIES, SYMBOLS, begin, bills, charge, new_book, opportunities, step, summarize,
)

ROOT = Path(__file__).resolve().parents[1]
FILES = (*SOURCE, "src/backtest/shared_portfolio.py", "scripts/run_portfolio_shadow.py")
TRACK = ("weekly", "selected", "quarter", "guarded")
SCHEMA = """
CREATE TABLE anchor(pin TEXT PRIMARY KEY);
CREATE TABLE cursor(id INTEGER PRIMARY KEY CHECK(id=1), state TEXT NOT NULL);
CREATE TABLE observations(t INTEGER PRIMARY KEY, payload TEXT NOT NULL, digest TEXT NOT NULL, committed INTEGER);
"""


def digest(value):
    return sha256(encode(value).encode()).hexdigest()


def protocol(revision, at):
    if not re.fullmatch("[0-9a-f]{40}", revision) or at <= 0:
        raise ValueError("invalid portfolio release")
    start = MONDAY + ((at + STEP - MONDAY) // WEEK + 1) * WEEK
    return {"id": "shared-portfolio-forward-v1", "release": revision, "registered": at, "start": start,
            "end": start + WEEKS * WEEK, "initial_per_portfolio": CAPITAL, "monthly": MONTHLY,
            "sources": {key: sha256((ROOT / key).read_bytes()).hexdigest() for key in FILES},
            "policies": {k: list(POLICIES[k]) for k in TRACK}, "orders_enabled": False,
            "feed": "public Binance USD-M", "primary": "quarter", "cost": "stress plus monthly overhead",
            "paper_approved": False, "live_approved": False}


def initial(reg):
    return {"due": reg["start"], "weeks": 0, "chain": digest(reg),
            "books": {k: new_book(k, "stress", bills(reg["start"], 12)) for k in TRACK}}


def register(state):
    reg = protocol(ROOT.name, now())
    state.mkdir(mode=0o700, exist_ok=False)
    (state / "records").mkdir()
    with closing(sqlite3.connect(state / "records/shadow.db")) as db, db:
        db.executescript(SCHEMA)
        db.execute("INSERT INTO anchor VALUES (?)", (digest(reg),))
        db.execute("INSERT INTO cursor VALUES (1,?)", (encode(initial(reg)),))
    with (state / "registration.json").open("xb") as fp:
        fp.write(encode(reg).encode())
    return {"sha256": digest(reg), "start": utc(reg["start"]), "end": utc(reg["end"])}


def query(asset, endpoint, start, end, limit, **kwargs):
    if asset not in SYMBOLS or endpoint not in ("klines", "fundingRate"):
        raise ValueError("unapproved data source")
    qs = urlencode(dict(symbol=asset + "USDT", startTime=start, endTime=end - 1, limit=limit, **kwargs))
    with urlopen("https://fapi.binance.com/fapi/v1/" + endpoint + "?" + qs, timeout=6) as res:
        raw = res.read(100001)
    rows = json.loads(raw)
    if len(raw) > 100000 or not isinstance(rows, list) or len(rows) > limit:
        raise ValueError("unexpected public feed")
    return rows


def candles(asset, t, interval, count):
    start = t - interval * count
    rows = query(asset, "klines", start, t, count, interval={DAY: "1d", BLOCK: "4h", STEP: "5m"}[interval])
    out = []
    for u, r in zip(range(start, t, interval), rows, strict=True):
        q = Candle(*map(float, r[1:5]))
        if (r[0] != u or r[6] != u + interval - 1 or not all(map(isfinite, q))
                or not 0 < q.low <= min(q.open, q.close) <= max(q.open, q.close) <= q.high):
            raise ValueError("bad or misaligned candle")
        out.append(q)
    return out


def observe(cursor, reg):
    t = cursor["due"]
    u = t - STEP
    assets = sorted({s for book in cursor["books"].values() for s in book["positions"]})
    bars = {s: candles(s, t, STEP, 1)[0] for s in assets}
    rates = {}
    if u % (DAY // 24) == 0:
        for s in assets:
            rows = query(s, "fundingRate", u, t, 2)
            if len(rows) != len(list(settlements(s, u - 1, u))):
                raise ValueError("funding not yet published or frequency changed")
            if rows:
                row, = rows
                rate = float(row["fundingRate"])
                if (row["symbol"] != s + "USDT" or not u <= row["fundingTime"] < u + 60000
                        or not isfinite(rate) or abs(rate) > .1):
                    raise ValueError("invalid funding")
                rates[s] = rate
    warmup = None
    if t < reg["end"] and (t - reg["start"]) % WEEK == 0:
        warmup = {s: {"days": [b.close for b in candles(s, t, DAY, 31)],
                      "blocks": [b.close for b in candles(s, t, BLOCK, 7)]} for s in SYMBOLS}
    return {"bars": bars, "funding": rates, "warmup": warmup}


def transition(cursor, reg, data):
    t = cursor["due"]
    books = cursor["books"]
    bars = {s: Candle(*values) for s, values in data["bars"].items()}
    active = {s for book in books.values() for s in book["positions"]}
    expected = {s for s in active if list(settlements(s, t - STEP - 1, t - STEP))}
    if bars.keys() != active or data["funding"].keys() != expected:
        raise ValueError("incomplete shared mark")
    fills = {k: step(b, t - STEP, bars, data["funding"]) if b["positions"] else []
             for k, b in books.items()}
    if t == reg["end"]:
        for b in books.values():
            charge(b, t - 1)
        cursor["due"] = None
    else:
        new_week = (t - reg["start"]) % WEEK == 0
        w = t - (t - reg["start"]) % WEEK
        if new_week:
            signals, pairs = opportunities(w, data["warmup"])
            for book in books.values():
                begin(book, w, signals, pairs)
            cursor["weeks"] += 1
        if any(b["positions"] for b in books.values()):
            cursor["due"] = t + (2 if new_week else 1) * STEP
        else:
            cursor["due"] = w + WEEK
    cursor["chain"] = digest([cursor["chain"], t, data])
    return fills


def read_cursor(db):
    cursor = json.loads(db.execute("SELECT state FROM cursor WHERE id=1").fetchone()[0])
    last = db.execute("SELECT t, digest, committed FROM observations ORDER BY t DESC LIMIT 1").fetchone()
    if last and (last[2] is None or not last[0] <= last[2] < last[0] + STEP or digest(cursor) != last[1]):
        raise ValueError("missing, late or inconsistent portfolio receipt")
    return cursor


def tick(db, reg, instant):
    cursor = read_cursor(db)
    t = cursor["due"]
    if t is None or instant < t:
        return
    if instant >= t + STEP:
        raise ValueError("missed portfolio deadline; no backfill")
    data = observe(cursor, reg)
    transition(cursor, reg, data)
    with db:
        db.execute("INSERT INTO observations VALUES (?,?,?,NULL)", (t, encode(data), digest(cursor)))
        db.execute("UPDATE cursor SET state=? WHERE id=1", (encode(cursor),))
    # The commit, not the beginning of an HTTP request, must precede the next modeled open.
    with db:
        db.execute("UPDATE observations SET committed=? WHERE t=?", (now(), t))
    read_cursor(db)


def status(db, reg, instant):
    cursor = read_cursor(db)
    t = cursor["due"]
    return {"start": utc(reg["start"]), "end": utc(reg["end"]), "weeks_recorded": cursor["weeks"],
            "next": utc(t) if t is not None else None, "missed": t is not None and instant >= t + STEP,
            "orders_enabled": False, "sealed": instant < reg["end"] + STEP}


def final(db, reg, instant):
    stats = status(db, reg, instant)
    if stats["sealed"]:
        raise ValueError("portfolio outcome sealed")
    if stats["missed"]:
        raise ValueError("incomplete portfolio")
    cursor = initial(reg)
    trades = {k: [] for k in TRACK}
    for t, payload, pin, receipt in db.execute("SELECT * FROM observations ORDER BY t"):
        if t != cursor["due"] or receipt is None or not t <= receipt < t + STEP:
            raise ValueError("invalid receipt sequence")
        fills = transition(cursor, reg, json.loads(payload))
        if digest(cursor) != pin:
            raise ValueError("portfolio replay mismatch")
        for key in TRACK:
            trades[key].extend(fills[key])
    if cursor["due"] is not None or cursor["weeks"] != WEEKS:
        raise ValueError("incomplete portfolio")
    return {"coverage": stats, "paper_approved": False, "live_approved": False,
            "results": {k: summarize(cursor["books"][k], trades[k], []) for k in TRACK}}


def run(state, action):
    if action == "register":
        return register(state)
    raw = (state / "registration.json").read_bytes()
    reg = json.loads(raw)
    if reg != protocol(ROOT.name, reg["registered"]) or raw != encode(reg).encode():
        raise ValueError("registration changed")
    records = state / "records"
    path = records / "shadow.db"
    mode = "rw" if action == "tick" else "ro"
    with closing(sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True)) as db:
        if db.execute("SELECT pin FROM anchor").fetchall() != [(digest(reg),)]:
            raise ValueError("ledger mismatch")
        instant = now()
        if action == "final":
            return final(db, reg, instant)
        if action == "tick":
            tick(db, reg, instant)
            if instant >= reg["end"] + STEP:
                tmp = records / "final.tmp"
                tmp.write_text(encode(final(db, reg, instant)), encoding="ascii")
                tmp.replace(records / "final.json")
        return status(db, reg, instant)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "status", "tick", "final"))
    parser.add_argument("--state", required=True, type=Path)
    args = parser.parse_args()
    print(encode(run(args.state.resolve(), args.action)))
