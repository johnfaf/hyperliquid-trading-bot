"""Weekly public mainnet study. Freeze orders before simulation; no order transport."""
from argparse import ArgumentParser
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from scripts import recovery_mainnet as feed
from scripts.run_portfolio_shadow import FILES as BASE, digest
from scripts.run_trailing_shadow import MONDAY, WEEKS, encode, now
from src.backtest import portfolio_regime
from src.backtest.portfolio_recovery import (
    CAPITAL, FEE, FORWARD, MONTHLY, PRIMARY, STEP, WEEK, new_account, plan, settle, utc,
)
from src.backtest.shared_portfolio import bills, charge

ROOT = Path(__file__).resolve().parents[1]
FILES = (*BASE, "scripts/fetch_hyperliquid_replay_market.py", "scripts/portfolio_mainnet.py",
         "scripts/recovery_mainnet.py", "scripts/run_recovery_shadow.py",
         *("src/backtest/" + name + ".py" for name in (
             "portfolio_recovery", "portfolio_breadth", "portfolio_paths", "portfolio_intraday",
             "portfolio_selection", "monte_carlo")))
SCHEMA = """
CREATE TABLE anchor(pin TEXT PRIMARY KEY);
CREATE TABLE records(due INTEGER PRIMARY KEY, snapshot TEXT NOT NULL, payload TEXT NOT NULL,
                     digest TEXT NOT NULL, committed INTEGER);
"""


REGIME_ID = "regime-mainnet-v1"


def protocol(revision, at, *, regime=False):
    if not re.fullmatch("[0-9a-f]{40}", revision) or at <= 0:
        raise ValueError("invalid release or clock")
    start = MONDAY + ((at + STEP - MONDAY) // WEEK + 1) * WEEK
    files = (*FILES, "src/backtest/portfolio_regime.py")
    return {"id": REGIME_ID if regime else "recovery-mainnet-v1",
            "release": revision, "registered": at, "start": start,
            "end": start + WEEKS * WEEK, "feed": "Hyperliquid mainnet /info", "capital": CAPITAL,
            "monthly": MONTHLY, "fee": FEE, "impact": "stress",
            "arms": list(portfolio_regime.ARMS if regime else FORWARD),
            "primary": portfolio_regime.PRIMARY if regime else PRIMARY,
            "sources": {n: sha256((ROOT / n).read_bytes()).hexdigest() for n in files},
            "orders_enabled": False, "paper_approved": False, "live_approved": False}


def initial(reg):
    dates = bills(reg["start"], 12)
    accounts = {}
    for k in reg["arms"]:
        base = portfolio_regime.CONTROL if reg["id"] == REGIME_ID else k
        accounts[k] = {**new_account(base, "stress", dates), "policy": k}
    return {"due": reg["start"], "weeks": 0, "chain": digest(reg), "pending": None,
            "accounts": accounts}


def plans(reg, accounts, warm):
    w = warm["w"]
    if reg["id"] == REGIME_ID:
        state = portfolio_regime.observe(w, *feed.warm(warm), hourly=True)
        for book in accounts.values():
            charge(book, w)
        return {k: portfolio_regime.allocate(k, state) for k in accounts}
    state = feed.decision(warm)
    return {k: plan(book, w, state) for k, book in accounts.items()}


def transition(cursor, reg, payload):
    t = cursor["due"]
    previous = cursor["pending"]
    if t is None or ((t == reg["start"]) != (previous is None)):
        raise ValueError("invalid study cursor")
    if (previous is None) != (payload["elapsed"] is None):
        raise ValueError("unexpected observation")
    accounts = cursor["accounts"]
    if previous:
        if previous["w"] != t - WEEK:
            raise ValueError("out of sequence")
        # Reconstruct the prior order plan from the committed decision, not from the week's trade data.
        committed = plans(reg, accounts, previous)
        market = feed.complete(previous, payload["elapsed"], FEE)
        if reg["id"] == REGIME_ID:
            market = portfolio_regime.RegimeWeek(previous["w"], market.prices, market.rates,
                                                 market.spot, hourly=True, fee=FEE)
        for k, book in accounts.items():
            legs = committed[k]
            if digest(legs) != cursor["plans"][k]:
                raise ValueError("order plan changed")
            settle(book, market, legs)
        cursor["weeks"] += 1
    warm = payload["warm"]
    if t == reg["end"]:
        if warm is not None or cursor["weeks"] != WEEKS:
            raise ValueError("incomplete study")
        for book in accounts.values():
            charge(book, t - 1)
        cursor["due"] = None
    else:
        if not warm or warm["w"] != t:
            raise ValueError("incorrect warm-up")
        cursor["plans"] = {k: digest(legs) for k, legs in plans(reg, accounts, warm).items()}
        cursor["due"] = t + WEEK
    cursor["pending"] = warm
    cursor["chain"] = digest([cursor["chain"], t, payload])


def latest(db, reg):
    row = db.execute("SELECT due,snapshot,digest,committed FROM records ORDER BY due DESC LIMIT 1").fetchone()
    if not row:
        return initial(reg)
    t, raw, pin, committed = row
    cursor = json.loads(raw)
    if committed is None or not t <= committed < t + STEP or digest(cursor) != pin:
        raise ValueError("invalid or late decision")
    return cursor


def tick(db, reg, instant):
    cursor = latest(db, reg)
    t = cursor["due"]
    if t is None or instant < t:
        return
    if instant >= t + STEP:
        raise ValueError("missed decision; no backfill")
    payload = {"warm": feed.capture_warm(t) if t < reg["end"] else None,
               "elapsed": feed.capture_week(t - WEEK) if t > reg["start"] else None}
    transition(cursor, reg, payload)
    with db:
        db.execute("INSERT INTO records VALUES(?,?,?,?,NULL)", (t, encode(cursor), encode(payload), digest(cursor)))
    # The durable decision must predate the simulated open, including time spent on the network.
    with db:
        db.execute("UPDATE records SET committed=? WHERE due=?", (now(), t))
    latest(db, reg)


def report(db, reg, instant, detailed=False):
    cursor = latest(db, reg)
    due = cursor["due"]
    summary = {"start": utc(reg["start"]), "end": utc(reg["end"]), "completed_weeks": cursor["weeks"],
               "due": utc(due) if due is not None else None, "orders_enabled": False, "live_approved": False,
               "missed": due is not None and instant >= due + STEP, "checkpoint": cursor["weeks"] // 13 * 13}
    if detailed:
        if not summary["checkpoint"] or summary["missed"]:
            raise ValueError("no verified checkpoint")
        replay = initial(reg)
        for stamp, raw, pin, commit in db.execute("SELECT due,payload,digest,committed FROM records ORDER BY due"):
            if stamp != replay["due"] or commit is None or not stamp <= commit < stamp + STEP:
                raise ValueError("record gap")
            transition(replay, reg, json.loads(raw))
            if digest(replay) != pin:
                raise ValueError("replay mismatch")
            if replay["weeks"] == summary["checkpoint"]:
                summary["results"] = {k: {"balance": b["cash"], "dd_pct": b["dd"] * 100, "trades": b["trades"]}
                                      for k, b in replay["accounts"].items()}
                break
        if "results" not in summary:
            raise ValueError("missing checkpoint")
    return summary


def run(state, action, *, regime=False):
    path = state / "records" / "ledger.sqlite"
    registration = state / "registration.json"
    if action == "register":
        reg = protocol(ROOT.name, now(), regime=regime)
        state.mkdir(mode=0o700, exist_ok=False)
        path.parent.mkdir(mode=0o700)
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript(SCHEMA)
            db.execute("INSERT INTO anchor VALUES (?)", (digest(reg),))
        with registration.open("xb") as f:
            f.write(encode(reg).encode())
    raw = registration.read_bytes()
    reg = json.loads(raw)
    if raw != encode(protocol(ROOT.name, reg["registered"], regime=regime)).encode():
        raise ValueError("study lock changed")
    mode = "rw" if action == "tick" else "ro"
    with closing(sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True)) as db:
        if db.execute("SELECT pin FROM anchor").fetchall() != [(digest(reg),)]:
            raise ValueError("wrong registration")
        if action == "tick":
            tick(db, reg, now())
        return report(db, reg, now(), action == "report")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "tick", "status", "report"))
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--regime", action="store_true", help="Use a separate frozen overlay study")
    args = parser.parse_args()
    print(encode(run(args.state.resolve(), args.action, regime=args.regime)))
