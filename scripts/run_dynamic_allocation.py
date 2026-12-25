"""Independent dynamic allocation study. Public prices and flow only; no broker access."""
from argparse import ArgumentParser
from contextlib import closing
from functools import partial
from pathlib import Path
import sqlite3

from scripts import run_market_selector as ledger
from scripts.replay_dynamic_allocation import ARMS, CONTROLS, PRIOR_ARMS, evaluate_book, replay
from scripts.replay_market_selector import month
from scripts.replay_shared_sma import HOUR, STEP
from scripts.run_execution_selector import reference_records
from scripts.run_trailing_shadow import encode
from src.backtest.dynamic_allocation import decide, features, pressure, train
from src.backtest.maker_depth import capture
from src.backtest.market_selector import COINS

SEED = "0849c374f905a12309748139fc414e2dc979e437d9a8b51c61962416faa70353"


def protocol(at):
    reg = ledger.protocol(at)
    if reg["start"]-at < STEP+60000:
        reg["start"] += HOUR
        reg["end"] += HOUR
    del reg["cap"]
    reg.update(id="dynamic-allocation-hourly-v1", seed=SEED, arms=[*CONTROLS, *ARMS, "depth_control", "depth", "veto"],
               max_notional=reg["capital"]/3, volume_window_ms=STEP)
    return reg


def sample(db, kind, t):
    result = ledger.get(db, kind, t)
    if result is None:
        return {}
    start = t-STEP if kind == "flow" else t+STEP
    if result["start"] != start or result["end"] != start+STEP:
        raise ValueError("misaligned public sample")
    stamp = db.execute("SELECT committed FROM log WHERE kind=? AND t=?", (kind, t)).fetchone()[0]
    if stamp < start+STEP or (kind == "flow" and stamp >= t+STEP):
        raise ValueError("invalid sample commit time")
    return {c: v for c, v in result["quotes"].items() if v["status"] == "observed"}


def decision(closed, hour, volume, model):
    flow = pressure(volume["buy"], volume["sell"]) if volume else None
    row = features(closed, hour, flow)
    return dict(closed=closed, state=row, actions=decide(row, model))


def freeze(db, t, model, _fixed):
    flows = sample(db, "flow", t)
    return {c: decision(ledger.capture(c, t), t, flows.get(c), model) for c in COINS}


def evaluate(db, start, end):
    prices, rates = ({c: {} for c in COINS} for _ in range(2))
    for t in range(start, end, ledger.DAY):
        ledger.unpack(ledger.get(db, "market", t), t, prices, rates)
    observations, decisions, old, models, quotes = {}, {}, {}, {}, {}
    missed = []
    flow_count = 0
    for t in range(start, end, HOUR):
        fitted = ledger.get(db, "model", t)
        if fitted is not None:
            if fitted["cutoff"] != month(t) or month(t) in models:
                raise ValueError("invalid monthly model")
            models[month(t)] = fitted
        choices = ledger.get(db, "decision", t)
        if choices is None:
            missed.append(t)
            continue
        flows = sample(db, "flow", t)
        flow_count += len(flows)
        for c, q in sample(db, "depth", t).items():
            quotes[t+STEP, c] = q
        for c in COINS:
            item = choices[c]
            if item != decision(item["closed"], t, flows.get(c), models[month(t)]):
                raise ValueError("changed dynamic decision")
            observations[t+STEP, c] = item["state"]
            decisions[t, c] = item["state"], item["actions"]
            old[t, c] = item["state"], item["actions"]["365"]
    records = reference_records(prices, rates, old, observations, start, end)
    for r in records:
        r["market"] = old[r["at"]-STEP, r["coin"]][1]["market"]
    books = {}
    for arm in CONTROLS:
        books[arm], _ = evaluate_book(prices, rates, old, start, end, PRIOR_ARMS[arm], hourly=True)
    for arm in (*ARMS, "depth_control", "depth", "veto"):
        books[arm], _ = replay(prices, rates, decisions, start, end, arm, hourly=True, quotes=quotes)
    return dict(books=books, records=records, missed=missed, clean=not missed,
                coverage=dict(flow=flow_count, depth=len(quotes), expected=len(COINS)*(end-start)//HOUR))


def tick(db, reg, seed, instant):
    hour = instant // HOUR * HOUR
    for kind, t, start in (("flow", hour+HOUR, hour+HOUR-STEP), ("depth", hour, hour+STEP)):
        if reg["start"] <= t < reg["end"] and start-45000 <= instant < start:
            if kind == "depth" and ledger.get(db, "decision", t) is None:
                return
            if ledger.get(db, kind, t) is None:
                result = capture(start, extended=True)
                with db:
                    ledger.put(db, kind, t, result)
                    sample(db, kind, t)
            return
    ledger.tick(db, reg, seed, instant, trainer=train, recorder=partial(freeze, db), settle=evaluate)


def run(state, action, source=None):
    result = ledger.run(state, action, source, setup=protocol, process=tick)
    with closing(sqlite3.connect((state / "records/ledger.sqlite").as_uri()+"?mode=ro", uri=True)) as db:
        for kind in ("flow", "depth"):
            count, last = db.execute("SELECT count(*),max(t) FROM log WHERE kind=?", (kind,)).fetchone()
            result[kind+"_samples"] = count
            if action == "report" and last is not None:
                result[kind+"_available"] = sorted(sample(db, kind, last))
        if result["settled"] and action == "report":
            stamp = db.execute("SELECT max(t) FROM log WHERE kind='score'").fetchone()[0]
            result["coverage"] = ledger.get(db, "score", stamp)["coverage"]
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "tick", "status", "report"))
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--seed", type=Path)
    args = parser.parse_args()
    print(encode(run(args.state.resolve(), args.action, args.seed)))
