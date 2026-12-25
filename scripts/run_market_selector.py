"""Public data, paper decisions only. No account, signing key or order endpoint."""
from argparse import ArgumentParser
from contextlib import closing
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import sqlite3

from scripts.fetch_hyperliquid_replay_market import fetch_funding, post
from scripts.portfolio_mainnet import bars, snapshot
from scripts.replay_market_selector import month, outcomes, read
from scripts.replay_shared_sma import CAPITAL, END, HOUR, STEP, simulate, utc
from scripts.run_trailing_shadow import encode, now
from src.backtest.market_selector import ARMS, COINS, DIRECTION, decide, fit, observe

ROOT = Path(__file__).resolve().parents[1]
SEED = "8e5cf7d2024b207ffaf8cef8767414b26a92d469f2e0998fadfe978c78e4b925"
DAY = 24 * HOUR
SCHEMA = """
CREATE TABLE registration(pin TEXT PRIMARY KEY);
CREATE TABLE log(kind TEXT, t INTEGER, committed INTEGER, payload TEXT, pin TEXT, PRIMARY KEY(kind,t));
"""


def digest(value):
    return sha256(encode(value).encode()).hexdigest()


def protocol(at):
    start = (at // HOUR + 1) * HOUR
    if start < END:
        raise ValueError("seed not available at registration")
    return dict(id="market-selector-hourly-v1", registered=at, start=start, end=start + 28 * DAY,
                archive=(ROOT / ".archive-sha256").read_text().strip(), release=ROOT.name, seed=SEED,
                capital=CAPITAL, cap=750, arms=list(ARMS), entry_delay=STEP, orders_enabled=False)


def put(db, kind, t, value):
    raw, stamp = encode(value), now()
    if kind in ("decision", "model") and not t <= stamp < t + STEP:
        raise ValueError("late decision refused")
    db.execute("INSERT INTO log VALUES(?,?,?,?,?)", (kind, t, stamp, raw, digest([kind, t, stamp, raw])))


def get(db, kind, t):
    row = db.execute("SELECT committed,payload,pin FROM log WHERE kind=? AND t=?", (kind, t)).fetchone()
    if not row:
        return None
    stamp, raw, pin = row
    if pin != digest([kind, t, stamp, raw]):
        raise ValueError("changed evidence")
    if kind in ("decision", "model") and not t <= stamp < t + STEP:
        raise ValueError("late evidence")
    return json.loads(raw)


def capture(coin, t):
    start = t - 49 * HOUR
    raw = post({"type": "candleSnapshot", "req": {"coin": coin, "interval": "1h",
                "startTime": start, "endTime": t - 1}})
    values = []
    for at, item in zip(range(start, t, HOUR), raw, strict=True):
        if item["t"] != at or item["T"] != at + HOUR - 1 or item["i"] != "1h" or item["s"] != coin:
            raise ValueError("invalid hourly input")
        values.append(float(item["c"]))
    return values


def freeze(t, model, fixed):
    choices = {}
    for coin in COINS:
        closed = capture(coin, t)
        row = observe(closed, t)
        actions = {a: decide(row, a, model if a == "walk" else fixed) for a in ARMS}
        choices[coin] = dict(closed=closed, state=row, actions=actions)
    return choices


def market(t):
    data = {}
    for coin in COINS:
        rates = fetch_funding(coin, t, t+DAY)
        data[coin] = dict(bars=snapshot(coin, "5m", t, t+DAY),
                          rates={str(k): v for k, (_, v) in rates.items()})
    return data


def unpack(data, t, prices, rates):
    for c in COINS:
        prices[c].update(bars(data[c]["bars"], c, "5m", t, t+DAY))
        values = {int(k): v for k, v in data[c]["rates"].items()}
        if (sorted(values) != list(range(t, t+DAY, HOUR))
                or not all(isfinite(x) and abs(x) <= .1 for x in values.values())):
            raise ValueError("incomplete hourly funding")
        rates[c].update(values)


def evaluate(db, start, end):
    # Replaying each prefix preserves open holdings across day boundaries.
    # Window-end marks are never counted as realized training outcomes.
    prices, rates = ({c: {} for c in COINS} for _ in range(2))
    for t in range(start, end, DAY):
        unpack(get(db, "market", t), t, prices, rates)
    signals = {a: {} for a in ARMS}
    obs, actions = {}, {a: {} for a in ARMS}
    missed = []
    for t in range(start, end, HOUR):
        choice = get(db, "decision", t)
        if choice is None:
            missed.append(t)
            continue
        for c in COINS:
            key = t + STEP, c
            row = choice[c]["state"]
            if row != observe(choice[c]["closed"], t):
                raise ValueError("nonreproducible decision")
            obs[key] = row
            for arm, action in choice[c]["actions"].items():
                if action:
                    signals[arm].setdefault(t+STEP, []).append((c, DIRECTION[action] * row["factor"]))
                    actions[arm][key] = action
    books, records = {}, []
    for arm in (*ARMS, "walk_volatility"):
        source = "walk" if arm == "walk_volatility" else arm
        budget = "volatility" if arm == "walk_volatility" else "scaled"
        summary, trace = simulate(prices, rates, signals[source], start, end, budget, hourly=True)
        summary["marked_open"] = sum(o["reason"] == "window_end" for o in trace)
        books[arm] = summary
        if arm in ("sma", "momentum"):
            records.extend(outcomes(trace, obs, actions[arm]))
    return dict(books=books, records=records, missed=missed, clean=not missed)


def tick(db, reg, seed, instant, *, trainer=fit, recorder=freeze, settle=evaluate):
    start, end = reg["start"], reg["end"]
    hour = instant // HOUR * HOUR
    if start <= hour < end and instant < hour+STEP:
        if get(db, "decision", hour) is not None:
            return
        boundary = month(hour)
        model = None
        for t, in db.execute("SELECT t FROM log WHERE kind='model' AND t>=? ORDER BY t LIMIT 1", (boundary,)):
            model = get(db, "model", t)
        with db:
            if model is None:
                prior = db.execute("SELECT MAX(t) FROM log WHERE kind='score' AND t<=? AND committed<?",
                                   (boundary, boundary)).fetchone()[0]
                settled = get(db, "score", prior) if prior is not None else None
                additions = settled["records"] if settled and settled["clean"] else []
                model = trainer(seed["records"] + additions, boundary)
                put(db, "model", hour, model)
            put(db, "decision", hour, recorder(hour, model, seed.get("frozen")))
        return
    days = db.execute("SELECT count(*) FROM log WHERE kind='score'").fetchone()[0]
    due = start + days * DAY
    if due < end and instant >= due + DAY + 2 * STEP:
        data = market(due)
        with db:
            put(db, "market", due, data)
            put(db, "score", due + DAY, settle(db, start, due + DAY))


def run(state, action, source=None, *, setup=protocol, process=tick):
    folder, registration = state / "records", state / "registration.json"
    db_file, seed_file = folder / "ledger.sqlite", state / "seed.json"
    if action == "register":
        if source is None:
            raise ValueError("missing seed")
        reg = setup(now())
        read(source, reg["seed"])
        state.mkdir(mode=0o700, exist_ok=False)
        folder.mkdir(mode=0o700)
        seed_file.write_bytes(source.read_bytes())
        with closing(sqlite3.connect(db_file)) as db, db:
            db.executescript(SCHEMA)
            db.execute("INSERT INTO registration VALUES(?)", (digest(reg),))
        registration.write_text(encode(reg))
    reg = json.loads(registration.read_bytes())
    expected_reg = setup(reg["registered"])
    seed = read(seed_file, expected_reg["seed"])
    if reg != expected_reg or seed["cutoff"] != END:
        raise ValueError("registration mismatch")
    mode = "rw" if action == "tick" else "ro"
    with closing(sqlite3.connect(db_file.as_uri() + "?mode=" + mode, uri=True)) as db:
        if db.execute("SELECT pin FROM registration").fetchall() != [(digest(reg),)]:
            raise ValueError("wrong ledger")
        if action == "tick":
            process(db, reg, seed, now())
        captured, latest = db.execute("SELECT count(*),max(t) FROM log WHERE kind='decision'").fetchone()
        settled = db.execute("SELECT max(t) FROM log WHERE kind='score'").fetchone()[0]
        due = min(reg["end"], max(reg["start"], (now() - STEP) // HOUR * HOUR + HOUR))
        expected = (due - reg["start"]) // HOUR
        observed = db.execute("SELECT count(*) FROM log WHERE kind='decision' AND t<?", (due,)).fetchone()[0]
        result = dict(registered=digest(reg), start=utc(reg["start"]), orders_enabled=False,
                      captured=captured, missed=expected-observed, settled=utc(settled) if settled else None)
        if action == "report":
            if latest is not None:
                result["latest"] = {c: v["actions"] for c, v in get(db, "decision", latest).items()}
            if settled:
                result["books"] = get(db, "score", settled)["books"]
        return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "tick", "status", "report"))
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--seed", type=Path)
    args = parser.parse_args()
    print(encode(run(args.state.resolve(), args.action, args.seed)))
