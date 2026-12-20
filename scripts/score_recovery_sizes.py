"""Post-study gross sizing checks on the unchanged, unthrottled combined decisions."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

from scripts import portfolio_spot_inputs
from scripts.check_btc_risk_budget import join
from scripts.earlier_pair_inputs import load
from scripts.entry_validation_data import month
from scripts.run_btc_risk_exits import PREVIOUS
from scripts.run_direction_pair import reference
from scripts.run_entry_validation import write
from scripts.run_exit_protection import SOL, historical_files
from scripts.run_portfolio_breadth import SPOT
from scripts.run_portfolio_walk import WINDOWS, verify
from scripts.run_turnover_study import ROOT
from scripts.sol_exit_inputs import load_sol
from scripts.turnover_inputs import crypto, pinned
from src.backtest.portfolio_breadth import orders
from src.backtest.portfolio_paths import replay
from src.backtest.portfolio_recovery import DAY, WEEK, RecoveryWeek, inputs

PARENT = "0e448c776d9dc2c72a57cbeba2a6833f7aa73292fb549a66bee642193281d2f4"


def run(base, parent, out):
    old = historical_files(parent, PARENT)
    sources = dict(old["protocol"]["sources"])
    name = "scripts/score_recovery_sizes.py"
    sources[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    for f, h in sources.items():
        pinned(ROOT / f, h)
    out.mkdir(exist_ok=False, parents=True)
    hashes = {"protocol": write(out / "protocol.json", {"parent": PARENT, "sources": sources,
                                                        "exploratory": True})}
    meta = historical_files(base / "direction-pair/run-v1", PREVIOUS)
    info, _ = reference(base / "lower-turnover/run-v1")
    prices, rates = join(load(base / "direction-pair/earlier", meta["protocol"]["earlier_sha256"]),
                         crypto(base / "btc-entry-validation/data", base / "lower-turnover/inputs", info["inputs"]))
    prices["SOL"], rates["SOL"] = load_sol(base / "exit-protection/sol", SOL)
    spots = portfolio_spot_inputs.load(base / "portfolio-breadth/archives", SPOT)
    for key, (left, right) in WINDOWS.items():
        start, end = month(left), month(right)
        states = {w: inputs(w, prices, rates, spots)
                  for w in range(start + (4 * DAY - start) % WEEK, end - WEEK + 1, WEEK)}
        result = {}
        for label, (mode, fee) in old["protocol"]["costs"].items():
            markets = {w: RecoveryWeek(w, prices, rates, spots, fee=fee) for w in states}
            for pct in (100, 75, 50, 25, 20):
                cohort = [(w, markets[w], orders(state, "combined", pct / 100)) for w, state in states.items()]
                path = replay(cohort, mode, start, end, right - left, True)
                if pct == 100:
                    baseline = old[key]["results"]["combined_off"][label]
                    verify(path, {**baseline, "drawdown_pct": baseline["dd_pct"]})
                    continue
                result.setdefault(f"size{pct}", {})[label] = path
                if label == "billed":
                    print(key, pct, round(path["balance"], 2), round(path["cagr"], 2), round(path["dd_pct"], 2))
        hashes[key] = write(out / (key + ".json"), result)
    print("Size evidence:", write(out / "evidence.json", {"hashes": hashes, "live_approved": False,
                                                          "paper_approved": False}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("base", "parent", "out"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
