"""Paired shared-capital comparison. No order interface or account secrets."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from scripts import portfolio_extension as extension
from scripts import portfolio_spot_inputs, recovery_mainnet
from scripts.check_btc_risk_budget import join
from scripts.earlier_pair_inputs import load
from scripts.entry_validation_data import month
from scripts.run_btc_risk_exits import PREVIOUS
from scripts.run_direction_pair import reference
from scripts.run_entry_validation import write
from scripts.run_exit_protection import SOL, historical_files
from scripts.run_portfolio_breadth import SPOT
from scripts.run_portfolio_intraday import PARENT as BREADTH
from scripts.run_portfolio_walk import WINDOWS, verify
from scripts.run_turnover_study import ROOT
from scripts.sol_exit_inputs import load_sol
from scripts.turnover_inputs import crypto, pinned
from src.backtest.portfolio_recovery import (
    ARMS, CAPITAL, DAY, EXPENSIVE, FEE, PRIMARY, WEEK, RecoveryWeek, inputs, play,
)
from src.backtest.shared_portfolio import bills, utc

PARENT = "f9f067a464e56e259cc3388145042c0439eb6e0ed1fff9c3f54ac9e13c712b41"
NATIVE = "f60b5c04aa8610b357589377636ed4d80f8ecdf83e6da737ffc366220326dd18"
FILES = ("src/backtest/portfolio_recovery.py", "scripts/recovery_mainnet.py", "scripts/run_portfolio_recovery.py")
COSTS = {"normal_net": ("base", FEE), "billed": ("stress", FEE), "high_fee": ("stress", EXPENSIVE)}


def score(key, start, end, months, parent, make):
    dates = bills(start, months) if months else ([extension.DEC] if start == extension.START else [])
    result = {"start": utc(start), "end_exclusive": utc(end), "months": months, "results": {}}
    for label, (mode, fee) in COSTS.items():
        cohort = make(fee)
        for arm in ARMS:
            path = play(cohort, arm, mode, dates, end, months)
            if label != "high_fee" and arm in ("combined_off", "scaled"):
                baseline = "breadth" if arm == "combined_off" and key in ("proxy", "mainnet") else arm
                prior = parent[key]["results"][baseline][label]
                verify(path, {**prior, "drawdown_pct": prior["dd_pct"]})
            result["results"].setdefault(arm, {})[label] = path
    print(key, {k: (round(v["billed"]["balance"], 2), round(v["billed"]["dd_pct"], 2))
                for k, v in result["results"].items()}, flush=True)
    return result


def run(base, native, out):
    parent = historical_files(base / "portfolio-intraday/run-v1", PARENT)
    sources = {**parent["protocol"]["sources"], **{f: sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}}
    for f, h in sources.items():
        pinned(ROOT / f, h)
    policy = {"id": "portfolio-recovery-v1", "sources": sources, "parent": PARENT, "native": NATIVE,
              "capital": CAPITAL, "primary": PRIMARY, "arms": ARMS, "costs": COSTS, "windows": WINDOWS,
              "data_reused": True, "live_approved": False, "paper_approved": False}
    out.mkdir(parents=True, exist_ok=False)
    hashes = {"protocol": write(out / "protocol.json", policy)}
    data = json.loads(pinned(native, NATIVE))
    initial, elapsed = data["warm"], data["elapsed"]
    state = recovery_mainnet.decision(initial)
    start = initial["w"]

    def mainnet(fee):
        return [(recovery_mainnet.complete(initial, elapsed, fee), state)]

    live = score("mainnet", start, start + WEEK, None, parent, mainnet)
    hashes["mainnet"] = write(out / "mainnet.json", live)
    prior = base / "portfolio-breadth"
    meta = historical_files(base / "direction-pair/run-v1", PREVIOUS)
    info, _ = reference(base / "lower-turnover/run-v1")
    prices, rates = join(load(base / "direction-pair/earlier", meta["protocol"]["earlier_sha256"]),
                         crypto(base / "btc-entry-validation/data", base / "lower-turnover/inputs", info["inputs"]))
    prices["SOL"], rates["SOL"] = load_sol(base / "exit-protection/sol", SOL)
    spots = portfolio_spot_inputs.load(prior / "archives", SPOT)

    def window(key, left, right, months):
        weeks = range(left + (4 * DAY - left) % WEEK, right - WEEK + 1, WEEK)
        states = {w: inputs(w, prices, rates, spots) for w in weeks}

        def make(fee):
            return [(RecoveryWeek(w, prices, rates, spots, fee=fee), state) for w, state in states.items()]

        hashes[key] = write(out / (key + ".json"), score(key, left, right, months, parent, make))

    for key, (left, right) in WINDOWS.items():
        window(key, month(left), month(right), right - left)
    ext = json.loads(pinned(prior / "verified-v1/evidence.json", BREADTH))["extension"]
    original = sha256((prior / "run-v1/protocol.json").read_bytes()).hexdigest()
    extension.extend(prior / "extension", ext, original, prices, rates, spots)
    window("validation", extension.START, extension.STOP, None)
    window("proxy", start, start + WEEK, None)
    for f, h in sources.items():
        pinned(ROOT / f, h)
    print("Evidence:", write(out / "evidence.json", {"hashes": hashes, "live_approved": False,
                                                     "paper_approved": False}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("base", "native", "out"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
