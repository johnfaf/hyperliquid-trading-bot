"""Pinned shared portfolio challengers, walk-forward selection and joint risk simulation."""
from argparse import ArgumentParser
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts.check_btc_risk_budget import join
from scripts.earlier_pair_inputs import load
from scripts.entry_validation_data import month
from scripts.run_btc_risk_exits import PREVIOUS
from scripts.run_direction_pair import reference
from scripts.run_entry_validation import write
from scripts.run_exit_protection import PERIODS, SOL, historical_files
from scripts.run_turnover_study import ROOT
from scripts.sol_exit_inputs import load_sol
from scripts.turnover_inputs import crypto, pinned
from src.backtest.portfolio_paths import (
    IDLE, PATHS, SEED, SPAN, MarketWeek, evaluate, metrics, replay, sample_index, stress_paths,
)
from src.backtest.portfolio_selection import (
    CANDIDATES, CASH, CONFIDENCE_RISK, MAX_ASSET, MAX_GROSS, MIN_ACTIVE, REPORT, TRAIN, VOL_TARGET,
    candidates, choose, corr, quarter,
)
from src.backtest.shared_portfolio import CAPITAL, DAY, MONTHLY, SYMBOLS, WEEK, utc

PARENT = "d25e48cf59a447ce24f42efc743f8f1f1b231142a5d6b8c7aeabc8454e2b79ee"
FILES = ("scripts/run_portfolio_walk.py", "src/backtest/portfolio_selection.py",
         "src/backtest/portfolio_paths.py", "src/backtest/monte_carlo.py")
WINDOWS = {k: PERIODS[k] for k in ("joined", "continuous", "earlier", "2026")}
WINDOWS["after_training"] = (2023 * 12, WINDOWS["joined"][1])


def build(prices, rates):
    history, folds, decisions, states = [], [], [], []
    previous = None
    start, end = map(month, WINDOWS["joined"])
    for w in range(start, end - WEEK + 1, DAY):
        if datetime.fromtimestamp(w / 1000, UTC).weekday():
            continue
        if quarter(w) != previous:
            fold = choose(history, w)
            folds.append(fold)
            previous = quarter(w)
        state, orders = candidates(prices, w)
        arm = fold["chosen"].get(state, CASH)
        orders["walk"] = orders[arm]
        market = MarketWeek(w, prices, rates)
        decisions.append((w, market, orders))
        states.append({"week": utc(w), "regime": state, "walk": arm})
        # Only now record counterfactual outcomes for the next training cutoff.
        outcomes = {}
        for k in CANDIDATES.get(state, ()):
            if not orders[k]:
                outcomes[k] = IDLE
                continue
            _, high, low = evaluate(market, orders[k], CAPITAL, "stress")
            outcomes[k] = (*metrics(CAPITAL, high, low), True)
        history.append((w, state, outcomes))
    return decisions, states, folds


def verify(result, prior):
    if (result["trades"] != prior["trades"] or abs(result["balance"] - prior["balance"]) > 1e-6
            or abs(result["dd_pct"] - prior["drawdown_pct"]) > 1e-7):
        raise ValueError("portfolio reference drift")
    def order(row):
        return row["signal"], row["symbol"]

    for a, b in zip(sorted(result["fills"], key=order), sorted(prior["fills"], key=order), strict=True):
        if (any(a[k] != b[k] for k in ("symbol", "side", "signal", "exit_time", "quantity", "reason"))
                or any(abs(a[k] - b[k]) > 1e-7 for k in ("fees", "net", "entry", "exit", "funding"))):
            raise ValueError("prior fill mismatch")


def run_window(key, decisions, states, old):
    left, right = WINDOWS[key]
    start, end = month(left), month(right)
    months = right - left
    subset = [(row, state) for row, state in zip(decisions, states, strict=True) if start <= row[0] <= end - WEEK]
    results = {}
    samples = sample_index(len(subset)) if key in ("joined", "after_training", "continuous") else None
    for name in REPORT:
        scenario = {}
        cohort = [(w, market, orders[name]) for (w, market, orders), _ in subset]
        for label, mode, billed in (("base", "base", False), ("stress", "stress", False),
                                    ("normal_net", "base", True), ("billed", "stress", True)):
            path = replay(cohort, mode, start, end, months, billed)
            if key in old and name in ("quarter", "selected") and label != "normal_net":
                verify(path, old[key]["results"][name][label])
            scenario[label] = path
        ranked = sorted(scenario["stress"]["weeks"], key=lambda x: -x["net"])[:5]
        remove = {x["week"] for x in ranked if x["net"] > 0}
        omit = {w for w, _, _ in cohort if utc(w) in remove}
        reduced = replay(cohort, "stress", start, end, months, True, omit)
        scenario["without_five"] = {"weeks": sorted(remove), "balance": reduced["balance"],
                                    "cagr": reduced["cagr"], "dd_pct": reduced["dd_pct"]}
        if samples is not None:
            factors = [row["factors"] for row in scenario["stress"]["weeks"]]
            scenario["monte_carlo"] = stress_paths(factors, samples, months)
        results[name] = scenario
        b = scenario["billed"]
        print(key, name, round(b["balance"], 2), round(b["cagr"], 2), round(b["dd_pct"], 2), flush=True)
    for path in results.values():
        momentum = [x["factors"][0] - 1 for x in results["risk"]["stress"]["weeks"]]
        other = [x["factors"][0] - 1 for x in path["stress"]["weeks"]]
        path["vs_risk"] = {"correlation": corr(momentum, other) if len(set(other)) > 1 else None,
                           "concurrent": sum(x != 0 and y != 0 for x, y in zip(momentum, other, strict=True))}
    return {"start": utc(start), "end_exclusive": utc(end), "months": months,
            "states": [s for _, s in subset], "results": results}


def run(original, inputs, prior, earlier, direction, sol, parent, out):
    old = historical_files(parent, PARENT)
    sources = {**old["protocol"]["sources"], **{f: sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}}
    for k, h in sources.items():
        pinned(ROOT / k, h)
    info, _ = reference(prior)
    meta = historical_files(direction, PREVIOUS)
    protocol = {"id": "portfolio-walk-v1", "parent": PARENT, "sources": sources, "windows": WINDOWS,
                "capital": CAPITAL, "monthly": MONTHLY, "arms": REPORT, "candidates": CANDIDATES,
                "train_weeks": TRAIN, "refit": "quarterly", "min_active": MIN_ACTIVE,
                "vol_target": VOL_TARGET, "risk_unit": CONFIDENCE_RISK, "max_asset": MAX_ASSET,
                "max_gross": MAX_GROSS, "bootstrap": {"paths": PATHS, "seed": SEED, "block": SPAN},
                "numpy": np.__version__, "data_reused": True, "live_approved": False, "paper_approved": False}
    out.mkdir(parents=True, exist_ok=False)
    hashes = {"protocol": write(out / "protocol.json", protocol)}
    prices, rates = join(load(earlier, meta["protocol"]["earlier_sha256"]), crypto(original, inputs, info["inputs"]))
    prices["SOL"], rates["SOL"] = load_sol(sol, SOL)
    if not all(prices[s].keys() == prices["BTC"].keys() for s in SYMBOLS):
        raise ValueError("unaligned weekly markets")
    decisions, states, folds = build(prices, rates)
    hashes["folds"] = write(out / "folds.json", folds)
    for k in WINDOWS:
        result = run_window(k, decisions, states, old)
        hashes[k] = write(out / (k + ".json"), result)
    for k, h in sources.items():
        pinned(ROOT / k, h)
    print("Evidence:", write(out / "evidence.json", {"hashes": hashes, "live_approved": False, "paper_approved": False}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("original", "inputs", "prior", "earlier", "direction", "sol", "parent", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
