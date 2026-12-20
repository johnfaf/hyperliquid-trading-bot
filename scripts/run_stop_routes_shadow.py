"""Independent weekly paper comparison. Only public market inputs; no order commands."""
from argparse import ArgumentParser
from contextlib import closing
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import sqlite3

from scripts.fetch_hyperliquid_replay_market import HOUR, fetch_funding, post
from scripts.pilot_signals import candidates, monday
from scripts.portfolio_mainnet import bars, snapshot
from scripts.replay_stop_routes import ROUTES, STOPS, account, features, initial, week
from scripts.run_portfolio_shadow import candles
from scripts.run_trailing_shadow import WEEKS, encode, now
from src.backtest.exit_protection import BLOCK, STEP, WEEK, Trail, advance, utc, width

ROOT = Path(__file__).resolve().parents[1]
SCAN = 2 * STEP
ENTRY = 3 * STEP
SCHEMA = """
CREATE TABLE registration(pin TEXT PRIMARY KEY);
CREATE TABLE decisions(w INTEGER PRIMARY KEY, frozen TEXT, committed INTEGER, pin TEXT);
CREATE TABLE results(w INTEGER PRIMARY KEY, market TEXT, books TEXT, pin TEXT);
"""


def digest(x):
    return sha256(encode(x).encode()).hexdigest()


def protocol(at):
    start = monday(at) + WEEK
    return dict(id="stop-routes-public-v1", release=ROOT.name, registered=at, start=start,
                end=start + WEEKS * WEEK, stops=STOPS, routes=list(ROUTES),
                entry_offset_ms=ENTRY, pilot=100, cap=12, shared=10000, orders_enabled=False,
                archive=(ROOT / ".archive-sha256").read_text().strip())


def freeze(w):
    result = []
    cutoff = w + SCAN
    for plan in candidates(w):
        c = plan["coin"]
        start = cutoff - 289 * STEP
        tape = bars(snapshot(c, "5m", start, cutoff), c, "5m", start, cutoff)
        closes = [v.close for v in tape.values()]
        book = post({"type": "l2Book", "coin": c})
        bids, asks = book["levels"]
        bid, ask = float(bids[0]["px"]), float(asks[0]["px"])
        if (book["coin"] != c or not -1000 <= now() - book["time"] <= 5000 or not 0 < bid < ask
                or not all(0 < float(x["sz"]) < float("inf") for x in (bids[0], asks[0]))):
            raise ValueError("invalid live quote")
        spread = 20000 * (ask - bid) / (ask + bid)
        state = features(closes, plan["unit"] / plan["anchor"], plan["side"], spread)
        result.append(dict(plan=plan, half=(ask - bid) / 2, bid=bid, ask=ask, observed=book["time"],
                           frozen=state, prior_closes=closes))
    return result


def exit_data(coin, w):
    if coin == "ETH":
        return []
    # Binance feeds the frozen strategy exits, Hyperliquid feeds execution and funding.
    past = candles(coin, w, BLOCK, 7)
    recent = []
    for t in range(w, w + WEEK, 240 * STEP):
        end = min(w + WEEK, t + 240 * STEP)
        recent.extend(candles(coin, end, STEP, (end - t) // STEP))
    return [past, recent]


def model_exit(plan, data):
    w, coin, side = plan["week"], plan["coin"], plan["side"]
    expiry = w + WEEK - STEP
    if coin == "ETH":
        return expiry, "weekly"
    old, current = data
    if len(old) != 7 or len(current) != WEEK // STEP:
        raise ValueError("incomplete strategy week")
    from src.backtest.lower_turnover import Candle
    tape = {w - STEP - i * BLOCK: Candle(*v) for i, v in enumerate(reversed(old))}
    tape.update({w + i * STEP: Candle(*v) for i, v in enumerate(current)})
    if tape[w + STEP].open != plan["anchor"] or width(tape, w, side) != plan["multiple"]:
        raise ValueError("strategy history changed")
    trail, multiple = Trail(), plan["multiple"]
    for t in range(w + STEP, expiry - 2 * STEP, STEP):
        if t % BLOCK == 0:
            multiple = width(tape, t, side)
        trail, reason = advance(trail, tape[t], side, plan["anchor"], plan["unit"], multiple, coin == "SOL")
        if reason:
            return t + 2 * STEP, reason
    return expiry, "weekly"


def capture_market(w, frozen):
    return {r["plan"]["coin"]: dict(prices=snapshot(r["plan"]["coin"], "5m", w, w + WEEK),
                                   rates={str(t): v for t, (_, v) in fetch_funding(
                                       r["plan"]["coin"], w, w + WEEK).items()},
                                   exits=exit_data(r["plan"]["coin"], w)) for r in frozen}


def evaluate(w, frozen, market, books):
    rows, prices, rates = [], {}, {}
    for r in frozen:
        plan = r["plan"]
        coin = plan["coin"]
        if (coin in prices or plan["week"] != w or not w + SCAN - 5000 <= r["observed"] < w + ENTRY
                or not 0 < r["bid"] < r["ask"] or r["half"] != (r["ask"] - r["bid"]) / 2
                or r["frozen"] != features(
                r["prior_closes"], plan["unit"] / plan["anchor"], plan["side"],
                20000 * (r["ask"] - r["bid"]) / (r["ask"] + r["bid"]))):
            raise ValueError("duplicate or changed decision")
        item = market[coin]
        prices[coin] = bars(item["prices"], coin, "5m", w, w + WEEK)
        rates[coin] = {int(k): v for k, v in item["rates"].items()}
        if (sorted(rates[coin]) != list(range(w, w + WEEK, HOUR))
                or not all(isfinite(v) and abs(v) <= .1 for v in rates[coin].values())):
            raise ValueError("incomplete funding")
        end, reason = model_exit(plan, item["exits"])
        if end > w + ENTRY:
            rows.append(dict(at=w + ENTRY, symbol=coin, end=end, reason=reason, side=plan["side"],
                             weight=plan["weight"], frozen=r["frozen"], half=r["half"]))
    if rows:
        for name, capital in (("pilot", 100), ("shared", 10000)):
            results = week(rows, prices, rates, name == "pilot", hourly=True, balances=books[name])
            for k, (orders, path) in results.items():
                account(books[name].setdefault(k, initial(capital)), w + ENTRY, orders, path)
    return books


def read_decision(db, w):
    raw, committed, pin = db.execute("SELECT frozen,committed,pin FROM decisions WHERE w=?", (w,)).fetchone()
    if not w + SCAN <= committed < w + ENTRY or pin != digest([w, committed, raw]):
        raise ValueError("late or invalid decision")
    return json.loads(raw)


def tick(db, reg, instant):
    count = db.execute("SELECT count(*) FROM decisions").fetchone()[0]
    next_w = reg["start"] + count * WEEK
    if next_w < reg["end"] and next_w + SCAN <= instant < next_w + ENTRY:
        raw = encode(freeze(next_w))
        at = now()
        if not next_w + SCAN <= at < next_w + ENTRY:
            raise ValueError("late decision refused")
        with db:
            db.execute("INSERT INTO decisions VALUES(?,?,?,?)", (next_w, raw, at, digest([next_w, at, raw])))
        return
    # Settlement is separate from the time-critical decision. No backfilled entries.
    completed = db.execute("SELECT count(*) FROM results").fetchone()[0]
    w = reg["start"] + completed * WEEK
    if completed < count and instant >= w + WEEK + 4 * STEP:
        frozen = read_decision(db, w)
        market = capture_market(w, frozen)
        books = last_books(db)
        evaluate(w, frozen, market, books)
        with db:
            db.execute("INSERT INTO results VALUES(?,?,?,?)",
                       (w, encode(market), encode(books), digest([w, frozen, market, books])))
    if next_w < reg["end"] and instant >= next_w + ENTRY:
        raise ValueError("missed entry window; review required")


def last_books(db):
    row = db.execute("SELECT w,market,books,pin FROM results ORDER BY w DESC LIMIT 1").fetchone()
    if row is None:
        return {"pilot": {}, "shared": {}}
    w, data, raw, pin = row
    books = json.loads(raw)
    if digest([w, read_decision(db, w), json.loads(data), books]) != pin:
        raise ValueError("inconsistent settlement")
    return books


def run(state, action):
    path, registration = state / "records" / "ledger.sqlite", state / "registration.json"
    if action == "register":
        reg = protocol(now())
        state.mkdir(mode=0o700, exist_ok=False)
        path.parent.mkdir(mode=0o700)
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript(SCHEMA)
            db.execute("INSERT INTO registration VALUES (?)", (digest(reg),))
        with registration.open("xb") as f:
            f.write(encode(reg).encode())
    reg = json.loads(registration.read_bytes())
    if reg != protocol(reg["registered"]):
        raise ValueError("changed study")
    mode = "rw" if action == "tick" else "ro"
    with closing(sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True)) as db:
        if db.execute("SELECT pin FROM registration").fetchall() != [(digest(reg),)]:
            raise ValueError("wrong study")
        if action == "tick":
            tick(db, reg, now())
        captured = db.execute("SELECT count(*) FROM decisions").fetchone()[0]
        settled = db.execute("SELECT count(*) FROM results").fetchone()[0]
        due = reg["start"] + WEEK * captured
        status = dict(registered=digest(reg), captured=captured, settled=settled, orders_enabled=False,
                      next=utc(due + SCAN) if due < reg["end"] else None,
                      missed=due < reg["end"] and now() >= due + ENTRY)
        if action == "report":
            status["books"] = last_books(db)
        return status


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "tick", "status", "report"))
    parser.add_argument("--state", type=Path, required=True)
    args = parser.parse_args()
    print(encode(run(args.state.resolve(), args.action)))
