"""Offline frozen overlay and quarterly walk-forward research, never order submission."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from scripts import portfolio_spot_inputs, recovery_mainnet
from scripts.check_btc_risk_budget import join
from scripts.earlier_pair_inputs import load
from scripts.entry_validation_data import month
from scripts.run_btc_risk_exits import PREVIOUS
from scripts.run_direction_pair import reference
from scripts.run_entry_validation import write
from scripts.run_exit_protection import SOL, historical_files
from scripts.run_portfolio_breadth import SPOT
from scripts.run_portfolio_recovery import COSTS, NATIVE
from scripts.run_portfolio_walk import WINDOWS, verify
from scripts.run_turnover_study import ROOT
from scripts.sol_exit_inputs import load_sol
from scripts.turnover_inputs import crypto, pinned
from src.backtest.exit_protection import DAY, STEP, WEEK, settlements
from src.backtest.portfolio_breadth import BASKET
from src.backtest.portfolio_paths import evaluate, metrics, replay, sample_index, stress_paths
from src.backtest.portfolio_regime import (
    ARMS, CONTROL, PRIMARY, TRAIN, RegimeWeek, allocate, choose, observe,
)
from src.backtest.portfolio_selection import quarter
from src.backtest.shared_portfolio import CAPITAL, FEE, SYMBOLS, utc

PARENT = "0e448c776d9dc2c72a57cbeba2a6833f7aa73292fb549a66bee642193281d2f4"
FILES = ("scripts/run_portfolio_regime.py", "src/backtest/portfolio_regime.py")


def history(base):
    meta = historical_files(base / "direction-pair/run-v1", PREVIOUS)
    info, _ = reference(base / "lower-turnover/run-v1")
    prices, rates = join(load(base / "direction-pair/earlier", meta["protocol"]["earlier_sha256"]),
                         crypto(base / "btc-entry-validation/data", base / "lower-turnover/inputs", info["inputs"]))
    prices["SOL"], rates["SOL"] = load_sol(base / "exit-protection/sol", SOL)
    spots = portfolio_spot_inputs.load(base / "portfolio-breadth/archives", SPOT)
    return prices, rates, spots


def snapshot(w, prices, rates, spots):
    # Physically exclude entry and holding-period data from every feature input.
    before = {s: {u: prices[s][u] for u in range(w - 30 * DAY - STEP, w, DAY)} for s in SYMBOLS}
    paid = {s: {u: rates[s][u] for u in settlements(s, w - WEEK - 1, w - 1)} for s in SYMBOLS}
    spot = {s: {u: spots[s][u] for u in range(w - 33 * DAY, w, DAY)} for s in BASKET}
    spot.update({s: {w - STEP: spots[s][w - STEP]} for s in SYMBOLS})
    return observe(w, before, paid, spot)


def walk(tapes, start, end):
    history_rows, decisions, folds = [], {}, []
    selected = PRIMARY
    previous = None
    for w in range(start + (4 * DAY - start) % WEEK, end - WEEK + 1, WEEK):
        if previous != quarter(w):
            if len(history_rows) >= TRAIN:
                fold = choose(history_rows, w)
                folds.append(fold)
                selected = fold["selected"]
            previous = quarter(w)
        state = snapshot(w, *tapes)
        legs = {arm: allocate(arm, state) for arm in ARMS}
        legs["walk"] = legs[selected]
        decisions[w] = {"state": state, "chosen": selected, "legs": legs}
        market = RegimeWeek(w, *tapes)
        outcomes = {}
        for arm in ARMS:
            _, high, low = evaluate(market, legs[arm], CAPITAL, "stress")
            outcomes[arm] = metrics(CAPITAL, high, low)
        history_rows.append((w, outcomes))
    return decisions, folds


def compare(key, prior, decisions, markets, start, end, months):
    results = {}
    for label, (mode, fee) in COSTS.items():
        books = markets(fee)
        for arm in (*ARMS, "walk") if months else ARMS:
            rows = [(w, market, decisions[w]["legs"][arm]) for w, market in books.items()]
            path = replay(rows, mode, start, end, months or 1, bool(months))
            if not months:
                path["cagr"] = None
            if arm == CONTROL:
                ref = prior[key]["results"][arm][label]
                verify(path, {**ref, "drawdown_pct": ref["dd_pct"]})
            results.setdefault(arm, {})[label] = path
    print(key, {a: (round(v["billed"]["balance"], 2), round(v["billed"]["dd_pct"], 2))
                for a, v in results.items()}, flush=True)
    return {"start": utc(start), "end_exclusive": utc(end), "months": months, "results": results}


def simulate(base, out, prior):
    native = json.loads(pinned(base / "portfolio-recovery/native.json", NATIVE))
    warm = native["warm"]
    w = warm["w"]
    state = observe(w, *recovery_mainnet.warm(warm), hourly=True)
    decisions = {w: {"legs": {arm: allocate(arm, state) for arm in ARMS}}}
    source = recovery_mainnet.complete(warm, native["elapsed"], FEE)

    def native_market(fee):
        return {w: RegimeWeek(w, source.prices, source.rates, source.spot, hourly=True, fee=fee)}

    venue = compare("mainnet", prior, decisions, native_market, w, w + WEEK, None)
    hashes = {"mainnet": write(out / "mainnet.json", venue)}
    tapes = history(base)
    decisions, folds = walk(tapes, *map(month, WINDOWS["joined"]))
    hashes["decisions"] = write(out / "decisions.json", {"folds": folds, "weeks": decisions})
    for key, (left, right) in WINDOWS.items():
        start, end = month(left), month(right)

        def markets(fee, start=start, end=end):
            return {t: RegimeWeek(t, *tapes, fee=fee) for t in decisions if start <= t <= end - WEEK}

        result = compare(key, prior, decisions, markets, start, end, right - left)
        if key == "joined":
            idx = sample_index(len(decisions))
            books = markets(FEE)
            stress = {}
            for arm in ARMS:
                factors = []
                for t, market in books.items():
                    _, high, low = evaluate(market, decisions[t]["legs"][arm], CAPITAL, "stress")
                    factors.append(metrics(CAPITAL, high, low))
                stress[arm] = stress_paths(factors, idx, right - left)
            hashes["bootstrap"] = write(out / "bootstrap.json", stress)
        hashes[key] = write(out / (key + ".json"), result)
    return hashes


def run(base, out):
    prior = historical_files(base / "portfolio-recovery/run-v1", PARENT)
    sources = {**prior["protocol"]["sources"], **{f: sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}}
    for name, digest in sources.items():
        pinned(ROOT / name, digest)
    out.mkdir(parents=True, exist_ok=False)
    policy = {"id": "portfolio-regime-v1", "sources": sources, "parent": PARENT, "native": NATIVE,
              "capital": CAPITAL, "primary": PRIMARY, "arms": ARMS, "costs": COSTS, "windows": WINDOWS,
              "train": TRAIN, "selector": "quarterly prior 52w return minus drawdown, stress, before hosting",
              "fallback": PRIMARY, "data_reused": True, "live_approved": False, "paper_approved": False}
    hashes = {"protocol": write(out / "protocol.json", policy)}
    hashes.update(simulate(base, out, prior))
    for name, digest in sources.items():
        pinned(ROOT / name, digest)
    print("Evidence:", write(out / "evidence.json", {"hashes": hashes, "live_approved": False,
                                                     "paper_approved": False}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("base", "out"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
