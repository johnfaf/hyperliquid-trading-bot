"""Isolated maker allocation observer, including five minutes of hourly public depth."""
from argparse import ArgumentParser
from contextlib import closing
from functools import partial
from pathlib import Path
import sqlite3

from scripts import run_execution_selector as shared
from scripts import run_market_selector as ledger
from scripts.replay_maker_allocation import ARMS, evaluate_book
from scripts.replay_shared_sma import HOUR, STEP
from scripts.run_trailing_shadow import encode
from src.backtest.maker_allocation import choose, train
from src.backtest.maker_depth import capture
from src.backtest.market_selector import COINS

SEED = "0849c374f905a12309748139fc414e2dc979e437d9a8b51c61962416faa70353"
# Minute zero is already gone when observations are committed.
FORWARD = {k: v for k, v in ARMS.items() if v.wait > 0}


def protocol(at):
    reg = ledger.protocol(at)
    del reg["cap"]
    reg.update(id="maker-allocation-hourly-v1", seed=SEED, arms=list(FORWARD),
               max_notional=reg["capital"]/3, depth_window_ms=STEP)
    return reg


def select(row, _coin, model):
    return choose(row, model)


def evaluate(db, start, end):
    prices, rates, decisions, obs, missed = shared.rebuild(db, start, end, select)
    records = shared.reference_records(prices, rates, decisions, obs, start, end)
    for r in records:
        r["market"] = decisions[r["at"] - STEP, r["coin"]][1]["market"]
    depth = {}
    for t in range(start, end, HOUR):
        result = ledger.get(db, "depth", t)
        if result is None:
            continue
        if result["start"] != t+STEP or result["end"] != t+2*STEP:
            raise ValueError("wrong depth interval")
        for c in COINS:
            quote = result["quotes"][c]
            if quote["status"] == "observed":
                depth[t, c] = quote
    books = {}
    for arm, policy in FORWARD.items():
        row, trace = evaluate_book(prices, rates, decisions, start, end, policy, hourly=True)
        if policy.wait == 1 and policy.depth is not None:
            observed = supported = 0
            for trade in trace:
                q = depth.get((trade["decision_at"], trade["coin"]))
                if q and trade["posted"] == "filled":
                    observed += 1
                    supported += q["bid" if trade["side"] > 0 else "ask"]["supported"]
            # Independent quote check, not a replacement price or a fill guarantee.
            row.update(covered_maker_entries=observed, top_size_supported=supported)
        books[arm] = row
    return dict(books=books, records=records, missed=missed, clean=not missed,
                depth_windows=len(depth), expected_windows=(end-start)//HOUR*len(COINS))


def tick(db, reg, seed, instant):
    hour = instant // HOUR * HOUR
    if (reg["start"] <= hour < reg["end"] and hour+STEP-45000 <= instant < hour+STEP
            and ledger.get(db, "decision", hour) is not None):
        if ledger.get(db, "depth", hour) is None:
            sample = capture(hour+STEP)
            with db:
                ledger.put(db, "depth", hour, sample)
        return
    ledger.tick(db, reg, seed, instant, trainer=train, recorder=partial(shared.freeze, selector=select),
                settle=evaluate)


def run(state, action, source=None):
    result = ledger.run(state, action, source, setup=protocol, process=tick)
    with closing(sqlite3.connect((state / "records/ledger.sqlite").as_uri()+"?mode=ro", uri=True)) as db:
        count, last = db.execute("SELECT count(*),max(t) FROM log WHERE kind='depth'").fetchone()
        result["depth_samples"] = count
        if last is not None and action == "report":
            result["latest_depth"] = ledger.get(db, "depth", last)
        if result["settled"] and action == "report":
            stamp = db.execute("SELECT max(t) FROM log WHERE kind='score'").fetchone()[0]
            score = ledger.get(db, "score", stamp)
            result["coverage"] = [score["depth_windows"], score["expected_windows"]]
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "tick", "status", "report"))
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--seed", type=Path)
    args = parser.parse_args()
    print(encode(run(args.state.resolve(), args.action, args.seed)))
