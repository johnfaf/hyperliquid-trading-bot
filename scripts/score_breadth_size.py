"""Exploratory sizing sensitivity on historical breadth signals only, not validation."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

from scripts.check_btc_risk_budget import join
from scripts.earlier_pair_inputs import load
from scripts.run_btc_risk_exits import PREVIOUS
from scripts.run_direction_pair import reference
from scripts.run_entry_validation import write
from scripts.run_exit_protection import SOL, historical_files
from scripts.run_portfolio_walk import WINDOWS, month, verify
from scripts.run_turnover_study import ROOT
from scripts.sol_exit_inputs import load_sol
from scripts.turnover_inputs import crypto, pinned
from src.backtest.portfolio_breadth import orders
from src.backtest.portfolio_paths import MarketWeek, replay
from src.backtest.shared_portfolio import DAY, WEEK, utc

PARENT = "e26e22831d858dac05c5d75fca661380a1ca22f2491d998cfb731a5ec280dea7"


def score(base, parent, out):
    old = historical_files(parent, PARENT)
    sources = dict(old["protocol"]["sources"])
    key = "scripts/score_breadth_size.py"
    sources[key] = sha256((ROOT / key).read_bytes()).hexdigest()
    for f, h in sources.items():
        pinned(ROOT / f, h)
    out.mkdir(parents=True, exist_ok=False)
    hashes = {"protocol": write(out / "protocol.json", {
        "parent": PARENT, "sources": sources, "exploratory": True, "paper_approved": False, "live_approved": False,
    })}
    meta = historical_files(base / "direction-pair/run-v1", PREVIOUS)
    info, _ = reference(base / "lower-turnover/run-v1")
    prices, rates = join(load(base / "direction-pair/earlier", meta["protocol"]["earlier_sha256"]),
                         crypto(base / "btc-entry-validation/data", base / "lower-turnover/inputs", info["inputs"]))
    prices["SOL"], rates["SOL"] = load_sol(base / "exit-protection/sol", SOL)
    for key, (left, right) in WINDOWS.items():
        start, end = month(left), month(right)
        dates = range(start + (4 * DAY - start) % WEEK, end - WEEK + 1, WEEK)
        baseline = old[key]["results"]["breadth"]
        cohort = []
        for w, state, row in zip(dates, old[key]["states"], baseline["billed"]["weeks"], strict=True):
            if utc(w) != row["week"]:
                raise ValueError("weekly alignment")
            cohort.append((w, MarketWeek(w, prices, rates), state))
        result = {}
        for pct in (100, 75, 50, 25):
            schedule = [(w, market, orders(state, "breadth", pct / 100)) for w, market, state in cohort]
            for label, mode in (("billed", "stress"), ("normal_net", "base")):
                path = replay(schedule, mode, start, end, right - left, True)
                if pct == 100:
                    prior = baseline[label]
                    verify(path, {**prior, "drawdown_pct": prior["dd_pct"]})
                else:
                    result.setdefault(f"breadth{pct}", {})[label] = path
                if label == "billed":
                    print(key, pct, round(path["balance"], 2), round(path["cagr"], 2), round(path["dd_pct"], 2))
        hashes[key] = write(out / (key + ".json"), result)
    print("Sensitivity:", write(out / "evidence.json", {"hashes": hashes, "live_approved": False,
                                                       "paper_approved": False}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("base", "parent", "out"):
        parser.add_argument(arg, type=Path)
    score(**vars(parser.parse_args()))
