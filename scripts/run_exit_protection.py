"""Compare fixed exit policies on separate $10k BTC, ETH and SOL historical accounts."""
from argparse import ArgumentParser
from datetime import UTC, datetime
from hashlib import sha256
import json
from pathlib import Path

from scripts.check_btc_risk_budget import FIRST_RUN, WINDOW_SET, join
from scripts.earlier_pair_inputs import load
from scripts.entry_validation_data import month
from scripts.run_btc_risk_exits import PREVIOUS
from scripts.run_direction_pair import reference
from scripts.run_entry_validation import write
from scripts.run_turnover_study import ROOT, WINDOWS, screen
from scripts.sol_exit_inputs import load_sol
from scripts.turnover_inputs import crypto, pinned
from src.backtest.exit_protection import (
    ARMS, CAPITAL, COSTS, DAY, FEE_BPS, SLIPPAGE_BPS, WEEK, compare, schedule_exit, signal, utc,
)

BUDGET = "32cdc03aa77fcb391c37c55d8c0ddcc5f61fe4412c67adc233e64557199a30c5"
SOL = "1298bf0356e6dc02c4f29ff6caa1cf0a77379356717104273d7c042ac88c9054"
PERIODS = {**WINDOW_SET, **{k: v for k, v in WINDOWS.items() if k.isdigit()}}
FILES = ("scripts/run_exit_protection.py", "scripts/sol_exit_inputs.py", "src/backtest/exit_protection.py")


def window(tape, rates, symbol, bounds, monthly, prior=None):
    start, stop = map(month, bounds)
    overhead = monthly * (bounds[1] - bounds[0])
    positions = []
    for t in range(start, stop - WEEK + 1, DAY):
        if datetime.fromtimestamp(t / 1000, UTC).weekday() == 0:
            p = signal(tape, t, symbol)
            if p:
                positions.append(p)
    results = {}
    for arm in ARMS:
        plans = [schedule_exit(p, tape, arm) for p in positions]
        result = compare(plans, tape, rates, symbol, overhead)
        if prior is not None and arm in prior and result != prior[arm]:
            raise ValueError(f"{arm} does not reproduce previous ledger")
        results[arm] = result
    return {"symbol": symbol, "start": utc(start), "end_exclusive": utc(stop),
            "overhead": overhead, "results": results,
            "risk_flags": {k: screen(v["stress"], overhead) for k, v in results.items()}}


def historical_files(folder, digest):
    manifest = json.loads(pinned(folder / "evidence.json", digest))
    return {name: json.loads(pinned(folder / (name + ".json"), h)) for name, h in manifest["hashes"].items()}


def run(original, inputs, prior, earlier, direction, first, budget, sol, out):
    old = historical_files(budget, BUDGET)
    initial = historical_files(first, FIRST_RUN)
    parent = historical_files(direction, PREVIOUS)
    info, _ = reference(prior)
    sources = {**old["protocol"]["sources"], **{n: sha256((ROOT / n).read_bytes()).hexdigest() for n in FILES}}
    for name, h in sources.items():
        pinned(ROOT / name, h)
    monthly = info["overhead_month"]
    protocol = {"id": "exit-protection-v1", "sources": sources, "budget": BUDGET,
                "sol_manifest": SOL, "periods": PERIODS, "costs": COSTS, "initial": CAPITAL,
                "overhead_month": monthly, "fee_bps": FEE_BPS, "slippage_bps": SLIPPAGE_BPS,
                "rules": ARMS, "adaptive": "0.75 to 1.50 daily sigma; six prior 4h changes, ratchet",
                "early": "one daily sigma adverse close, delayed execution",
                "historical_only": True, "live_approved": False, "paper_approved": False}
    out.mkdir(parents=True, exist_ok=False)
    receipts = {"protocol": write(out / "protocol.json", protocol)}
    prices, rates = join(load(earlier, parent["protocol"]["earlier_sha256"]), crypto(original, inputs, info["inputs"]))
    prices["SOL"], rates["SOL"] = load_sol(sol, SOL)
    if not prices["BTC"].keys() == prices["SOL"].keys() == prices["ETH"].keys():
        raise ValueError("bar dates disagree")
    for asset in COSTS:
        for period, bounds in PERIODS.items():
            control = None
            if asset == "BTC":
                control = (old if period in old else initial)[period]["results"]
                if not {"direction", "trail"} <= control.keys():
                    raise ValueError("missing control")
            result = window(prices[asset], rates[asset], asset, bounds, monthly, control)
            key = asset + "-" + period
            receipts[key] = write(out / (key + ".json"), result)
            print(key, {k: round(v["base"]["measured_balance"], 2)
                        for k, v in result["results"].items()}, flush=True)
    for name, h in sources.items():
        pinned(ROOT / name, h)
    print("Evidence:", write(out / "evidence.json", {"hashes": receipts, "paper_approved": False,
                                                    "live_approved": False}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("original", "inputs", "prior", "earlier", "direction", "first", "budget", "sol", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
