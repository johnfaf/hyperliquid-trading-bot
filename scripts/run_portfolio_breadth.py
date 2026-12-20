"""Run the shared portfolio hypotheses with a separately pinned two-week extension."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from scripts import portfolio_extension as extra
from scripts import portfolio_spot_inputs
from scripts.check_btc_risk_budget import join
from scripts.earlier_pair_inputs import load
from scripts.entry_validation_data import month
from scripts.run_btc_risk_exits import PREVIOUS
from scripts.run_direction_pair import reference
from scripts.run_entry_validation import write
from scripts.run_exit_protection import SOL, historical_files
from scripts.run_portfolio_walk import WINDOWS, verify
from scripts.run_turnover_study import ROOT
from scripts.sol_exit_inputs import load_sol
from scripts.turnover_inputs import crypto, pinned
from src.backtest.portfolio_breadth import ARMS, BASKET, CAPITAL, PRIMARY, schedule, simulate, utc

PARENT = "9d905a2c62af52802f78452304b2d1af62dced52d17ea286d8ac29b02efe6eba"
SPOT = "e8d50a10e595508da12638a1daa8b4a25a222d516d34effb38ee92fbeb6bbfa5"
FILES = ("scripts/run_portfolio_breadth.py", "scripts/portfolio_extension.py",
         "scripts/portfolio_spot_inputs.py", "scripts/run_portfolio_shadow.py",
         "src/backtest/portfolio_breadth.py")


def run(base, folder, out, extension_pin=None):
    parent = historical_files(base / "portfolio-walk/run-v1", PARENT)
    sources = {**parent["protocol"]["sources"], **{f: sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}}
    for f, h in sources.items():
        pinned(ROOT / f, h)
    protocol = {"id": "portfolio-breadth-v1", "sources": sources, "parent": PARENT, "spot": SPOT,
                "basket": BASKET, "capital": CAPITAL, "arms": ARMS, "primary": PRIMARY,
                "primary_cost": "stress", "windows": WINDOWS, "start": utc(extra.START), "end": utc(extra.STOP),
                "historical_reuse": True, "live_approved": False, "paper_approved": False}
    out.mkdir(exist_ok=False, parents=True)
    digest = write(out / "protocol.json", protocol)
    lock = digest
    # The first comparison aborted on a parent metric renamed to dd_pct.
    # Accept the original seal only for the exact published extension and rules.
    if extension_pin == "4db5dcd1bf619c91fd881dc9a771e49502258751ca007db436315e484522ab9a":
        lock = "84bc4fe050ff2ac9e5212cd9fe8d0d058c75020f780d1f8f78d724ff7ba603f3"
        original = json.loads(pinned(folder / "run-v1/protocol.json", lock))
        original["sources"][FILES[0]] = sources[FILES[0]]
        if original != json.loads((out / "protocol.json").read_bytes()):
            raise ValueError("changed validation rules")
    print("Locked", lock, flush=True)
    hashes = {"protocol": digest}
    extension = folder / "extension"
    if not extension_pin:
        extension_pin = extra.capture(extension, lock)
    print("Extension", extension_pin, flush=True)
    meta = historical_files(base / "direction-pair/run-v1", PREVIOUS)
    info, _ = reference(base / "lower-turnover/run-v1")
    prices, rates = join(load(base / "direction-pair/earlier", meta["protocol"]["earlier_sha256"]),
                         crypto(base / "btc-entry-validation/data", base / "lower-turnover/inputs", info["inputs"]))
    prices["SOL"], rates["SOL"] = load_sol(base / "exit-protection/sol", SOL)
    spots = portfolio_spot_inputs.load(folder / "archives", SPOT)
    print("Prior data validated", flush=True)

    def score(key, start, end, months):
        cohort = list(schedule(start, end, prices, rates, spots))
        if key == "validation" and len(cohort) != 2:
            raise ValueError("incomplete extension")
        result = {"start": utc(start), "end_exclusive": utc(end), "months": months,
                  "states": [v for _, v in cohort], "results": {}}
        for arm in ARMS:
            result["results"][arm] = {}
            for label, mode in (("normal_net", "base"), ("billed", "stress")):
                path = simulate(cohort, arm, mode, start, end, months)
                if key in parent and arm in ("quarter", "selected"):
                    prior = parent[key]["results"][arm][label]
                    verify(path, {**prior, "drawdown_pct": prior["dd_pct"]})
                result["results"][arm][label] = path
            print(key, arm, round(path["balance"], 2), round(path["dd_pct"], 2), flush=True)
        hashes[key] = write(out / (key + ".json"), result)

    for key, (left, right) in WINDOWS.items():
        score(key, month(left), month(right), right - left)
    extra.extend(extension, extension_pin, lock, prices, rates, spots)
    score("validation", extra.START, extra.STOP, None)
    for f, h in sources.items():
        pinned(ROOT / f, h)
    print("Evidence:", write(out / "evidence.json", {"hashes": hashes, "extension": extension_pin,
                                                     "live_approved": False, "paper_approved": False}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--extension-pin")
    run(**vars(parser.parse_args()))
