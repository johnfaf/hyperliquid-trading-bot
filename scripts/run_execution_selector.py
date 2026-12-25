"""Independent hourly maker-first shadow. Public candles and funding only."""
from argparse import ArgumentParser
from pathlib import Path

from scripts import run_market_selector as ledger
from scripts.replay_execution_selector import ARMS, book
from scripts.replay_market_selector import month, outcomes
from scripts.replay_shared_sma import HOUR, SLIP, STEP
from scripts.run_trailing_shadow import encode
from src.backtest.execution_selector import select, train
from src.backtest.market_selector import COINS, observe

SEED = "d2b361236d2fd94332d08400834bcfff85dd550265500a4833a11f2050fe130d"


def protocol(at):
    reg = ledger.protocol(at)
    del reg["cap"]
    reg.update(id="execution-selector-hourly-v1", seed=SEED, arms=list(ARMS),
               monthly=True, max_notional=reg["capital"] / 3, adaptive_max_fraction=.44)
    return reg


def freeze(t, model, _fixed=None, *, selector=select):
    choices = {}
    for coin in COINS:
        closed = ledger.capture(coin, t)
        row = observe(closed, t)
        choices[coin] = dict(closed=closed, state=row, actions=selector(row, coin, model))
    return choices


def rebuild(db, start, end, selector):
    prices, rates = ({c: {} for c in COINS} for _ in range(2))
    for t in range(start, end, ledger.DAY):
        ledger.unpack(ledger.get(db, "market", t), t, prices, rates)
    decisions, obs, models = {}, {}, {}
    missed = []
    for t in range(start, end, HOUR):
        model = ledger.get(db, "model", t)
        if model is not None:
            if model["cutoff"] != month(t) or month(t) in models:
                raise ValueError("invalid model boundary")
            models[month(t)] = model
        choice = ledger.get(db, "decision", t)
        if choice is None:
            missed.append(t)
            continue
        for c in COINS:
            row = observe(choice[c]["closed"], t)
            pick = selector(row, c, models[month(t)])
            if row != choice[c]["state"] or pick != choice[c]["actions"]:
                raise ValueError("nonreproducible decision")
            decisions[t, c] = row, pick
            obs[t+STEP, c] = row
    return prices, rates, decisions, obs, missed


def reference_records(prices, rates, decisions, obs, start, end):
    records = []
    # Training labels always come from taker reference books, not selected trades.
    for source in ("sma", "momentum"):
        _, trace = book(prices, rates, decisions, start, end, (source, "scaled", None, SLIP),
                        hourly=True, delay=STEP)
        actions = {(o["at"], o["coin"]): o["action"] for o in trace}
        records.extend(outcomes(trace, obs, actions, by_coin=True))
    return records


def evaluate(db, start, end):
    prices, rates, decisions, obs, missed = rebuild(db, start, end, select)
    books = {}
    for arm, spec in ARMS.items():
        books[arm], _ = book(prices, rates, decisions, start, end, spec, hourly=True, delay=STEP)
    records = reference_records(prices, rates, decisions, obs, start, end)
    return dict(books=books, records=records, missed=missed, clean=not missed)


def tick(db, reg, seed, instant):
    ledger.tick(db, reg, seed, instant, trainer=train, recorder=freeze, settle=evaluate)


def run(state, action, source=None):
    return ledger.run(state, action, source, setup=protocol, process=tick)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "tick", "status", "report"))
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--seed", type=Path)
    args = parser.parse_args()
    print(encode(run(args.state.resolve(), args.action, args.seed)))
