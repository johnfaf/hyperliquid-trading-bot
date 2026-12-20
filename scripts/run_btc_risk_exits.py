"""Replay fixed BTC risk rules offline against the pinned direction-pair ledgers."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from scripts.earlier_pair_inputs import load
from scripts.entry_validation_data import month
from scripts.run_direction_pair import OLDER, PRIOR, SOURCES, reference
from scripts.run_entry_validation import write
from scripts.run_turnover_study import ROOT, WINDOWS, screen
from scripts.turnover_inputs import crypto, pinned
from src.backtest.btc_risk_exits import ARMS, FIXED, WEEKLY_TARGET, replay
from src.backtest.direction_pair import select
from src.backtest.lower_turnover import CAPITAL, FEE_BPS, HALF_SPREAD, SLIPPAGE_BPS, STEP, schedule, utc

PREVIOUS = "634dd392092b0df9f8a53df315d2724accec0a9e1a3aaca95903beb19b1b3dd0"
FILES = (*SOURCES, "src/backtest/btc_risk_exits.py", "scripts/run_btc_risk_exits.py")


def protocol(monthly):
    return {"id": "btc-risk-exits-v1", "direction_sha256": PREVIOUS,
            "sources": {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
            "windows": {**WINDOWS, **OLDER}, "arms": ARMS, "initial": CAPITAL,
            "fixed_fraction": FIXED, "weekly_target": WEEKLY_TARGET, "max_exposure": 1.,
            "sigma": "max of trailing 7 and 30 completed daily log-return sample deviations",
            "trend": "daily close loses 10-day average", "trail": "one daily sigma from prior extremes",
            "response_ms": STEP, "overhead_month": monthly, "fee_bps": FEE_BPS,
            "half_spread": HALF_SPREAD["BTC"], "slippage_bps": SLIPPAGE_BPS,
            "historical_only": True, "live_approved": False, "paper_approved": False}


def verify_control(control, previous):
    for mode in SLIPPAGE_BPS:
        stats = control[mode]
        clean = [{k: v for k, v in row.items() if k not in ("fraction", "reason", "trigger")}
                 for row in stats["fills"]]
        if {**stats, "fills": clean} != {k: v for k, v in previous[mode].items() if k != "change"}:
            raise ValueError("trade or accounting drift from pinned direction run")


def window(prices, funding, bounds, monthly, prior):
    left, right = bounds
    start, stop = month(left), month(right)
    overhead = (right - left) * monthly
    if (prior["start"], prior["end_exclusive"], prior["overhead"]) != (utc(start), utc(stop), overhead):
        raise ValueError("date or overhead mismatch")
    trades, _ = schedule([], prices, start, stop)
    selected, _, decisions = select(trades["momentum"], prices["BTC"], "direction")
    previous = prior["results"]["direction"]
    if decisions != previous["decisions"]:
        raise ValueError("entry decisions diverged")
    results = {}
    for arm in ARMS:
        results[arm] = replay(selected, prices["BTC"], funding["BTC"], overhead, arm)
        if arm == "direction":
            verify_control(results[arm], previous)
    return {"start": utc(start), "end_exclusive": utc(stop), "overhead": overhead,
            "prior_reproduced": True, "results": results,
            "risk_flags": {k: screen(v["stress"], overhead) for k, v in results.items()}}


def run(original, inputs, prior, earlier, direction, out):
    evidence = json.loads(pinned(direction / "evidence.json", PREVIOUS))["hashes"]
    old = json.loads(pinned(direction / "protocol.json", evidence["protocol"]))
    if old["prior_sha256"] != PRIOR or old["initial"] != CAPITAL:
        raise ValueError("wrong parent study")
    for name, digest in old["sources"].items():
        pinned(ROOT / name, digest)
    info, _ = reference(prior)
    monthly = info["overhead_month"]
    plan = protocol(monthly)
    out.mkdir(parents=True, exist_ok=False)
    hashes = {"protocol": write(out / "protocol.json", plan)}
    for group, loader, args in ((WINDOWS, crypto, (original, inputs, info["inputs"])),
                                (OLDER, load, (earlier, old["earlier_sha256"]))):
        prices, funding = loader(*args)
        for key, bounds in group.items():
            previous = json.loads(pinned(direction / (key + ".json"), evidence[key]))
            result = window(prices, funding, bounds, monthly, previous)
            hashes[key] = write(out / (key + ".json"), result)
            print(key, {k: round(v["base"]["measured_balance"], 2)
                        for k, v in result["results"].items()}, flush=True)
        del prices, funding
    if plan != protocol(monthly):
        raise ValueError("source changed during replay")
    digest = write(out / "evidence.json", {"hashes": hashes, "live_approved": False, "paper_approved": False})
    print("Evidence SHA-256:", digest)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("original", "inputs", "prior", "earlier", "direction", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
