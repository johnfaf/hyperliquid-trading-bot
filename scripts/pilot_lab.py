"""Read-only observer of the pilot ledger. No signer, Telegram transport or study writes."""
from contextlib import closing
from decimal import Decimal
import json
from pathlib import Path
import sqlite3
from time import sleep

from scripts.check_hyperliquid_execution import number, now
from scripts.fetch_hyperliquid_replay_market import fetch_funding
from scripts.pilot_costs import MAKER, SLIP_BPS, score, through, valuation
from scripts.pilot_execution import BUFFER, FEE, digest, encode
from scripts.pilot_forward import settle
from scripts.pilot_signals import STEP, follow

SLIP = Decimal(SLIP_BPS) / 10000
PRIOR = json.loads(Path(__file__).with_name("pilot_prior.json").read_bytes())


def read_only(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)
    db.row_factory = sqlite3.Row
    return db


def screen(db, ticket):
    prior = [value for end, value in PRIOR if end < ticket["issued"]]
    for raw, in db.execute("SELECT payload FROM legs WHERE selected=1 AND status='closed' ORDER BY week"):
        row = json.loads(raw)
        if row["closed"] < ticket["issued"]:
            prior.append(row["edge"])
    bid, ask = number(ticket["bid"]), number(ticket["ask"])
    return score(prior, 20000 * (ask - bid) / (ask + bid))


def capture(source, db):
    last = db.execute("SELECT max(week) FROM legs").fetchone()[0] or 0
    for week, raw, pick in source.execute(
            "SELECT week,candidates,entry FROM forward_weeks WHERE week>? AND candidates IS NOT NULL ORDER BY week",
            (last,)):
        selected = json.loads(pick)
        for t in json.loads(raw):
            if "blocked" in t or t["live"] is not False:
                continue
            coin = t["plan"]["coin"]
            comparison = dict(plan=t["plan"], issued=t["issued"], bid=t["bid"], ask=t["ask"],
                              stop=t["stop"], qty=t["qty"], cap=t["policy"]["entry_usd"],
                              screen=screen(db, t), last=t["issued"], maker="resting", trail={})
            db.execute("INSERT INTO legs VALUES (?,?,?,?,?,?)",
                       (week, coin, digest(t), int(t == selected), "watching", encode(comparison)))


def observe(row, venue):
    plan = row["plan"]
    coin, side = plan["coin"], plan["side"]
    row["trail"] = follow(plan, row["trail"], now())
    bid, ask = venue.book(coin)
    instant = now()
    if not 0 <= instant - row["last"] <= (60000 if row["maker"] == "resting" else STEP):
        return "gap"
    row["last"] = instant
    mark, opposite = (bid, ask) if side == 1 else (ask, bid)
    passive = number(row["bid" if side == 1 else "ask"])
    stopped = side * (mark - number(row["stop"])) <= 0
    closing = stopped or row["trail"].get("due", instant + 1) <= instant
    if row["maker"] == "resting":
        if instant < row["issued"] + STEP:
            if through(passive, opposite, side):
                row.update(maker="filled", passive=str(passive), filled_at=instant)
            elif closing:
                row["maker"] = "skipped"
        else:
            price = opposite * (1 + side * SLIP)
            mid = (number(row["ask"]) + number(row["bid"])) / 2
            if (not closing and 0 < bid < ask <= bid * (1 + BUFFER) and abs(price / mid - 1) <= BUFFER
                    and 10 <= number(row["qty"]) * price <= number(row["cap"])):
                row.update(maker="crossed", passive=str(price), filled_at=instant)
            else:
                row["maker"] = "skipped"
    if closing:
        row.update(closed=instant, target=str(mark), reason="stop" if stopped else row["trail"]["reason"])
        return "pricing"
    return "watching"


def price(row, rates):
    side, qty = row["plan"]["side"], number(row["qty"])
    start = number(row["ask" if side == 1 else "bid"])
    mark = number(row["target"])
    leave = mark * (1 - side * SLIP)
    mid = (number(row["bid"]) + number(row["ask"])) / 2

    def net(entry, fee):
        stub = dict(plan=row["plan"], issued=row["issued"], qty=str(qty), limit=str(entry))
        carry = number(settle(stub, leave, row["closed"], rates)["funding"])
        return valuation(entry, leave, qty, side, fee)["net"] - carry, carry

    baseline, funding = net(start * (1 + side * SLIP), FEE)
    post = number(0)
    if "passive" in row:
        post, _ = net(number(row["passive"]), MAKER if row["maker"] == "filled" else FEE)
    row.update(taker=str(baseline), post_first=str(post), filtered=str(baseline if row["screen"]["eligible"] else 0),
               edge=float((side * (mark - mid) - funding / qty) / mid * 10000), funding=str(funding))


def step(source, db, venue):
    with db:
        capture(source, db)
    active = db.execute("SELECT week,coin,status,payload FROM legs WHERE status IN ('watching','pricing')").fetchall()
    for week, coin, status, raw in active:
        row = json.loads(raw)
        try:
            if status == "watching":
                if now() - row["last"] < (4000 if row["maker"] == "resting" else 30000):
                    continue
                status = observe(row, venue)
            elif now() - row["last"] >= 30000:
                row["last"] = now()
                price(row, fetch_funding(coin, row["issued"] + 1, row["closed"]))
                status = "closed"
            else:
                continue
        except Exception as exc:
            print("Execution comparison", coin, type(exc).__name__, flush=True)
            if status == "watching":
                continue
        with db:
            db.execute("UPDATE legs SET status=?, payload=? WHERE week=? AND coin=?", (status, encode(row), week, coin))


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS legs(week INTEGER,coin TEXT, fingerprint TEXT UNIQUE,
        selected INTEGER,status TEXT,payload TEXT,PRIMARY KEY(week,coin))""")


def run(state, venue):
    with closing(read_only(state / "approvals.sqlite")) as source, closing(
            sqlite3.connect(state / "execution-study.sqlite", timeout=2)) as db:
        initialize(db)
        while True:
            try:
                step(source, db, venue)
            except Exception as exc:
                print("Execution comparison", type(exc).__name__, flush=True)
            sleep(5)
