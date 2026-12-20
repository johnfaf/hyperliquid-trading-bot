"""Retrospective exposure sensitivity for the BTC trailing exit, not an independent test."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from scripts.earlier_pair_inputs import load
from scripts.entry_validation_data import month
from scripts.run_btc_risk_exits import PREVIOUS
from scripts.run_direction_pair import OLDER, reference
from scripts.run_entry_validation import write
from scripts.run_turnover_study import ROOT, WINDOWS, screen
from scripts.turnover_inputs import crypto, pinned
from src.backtest.btc_risk_exits import plan, price
from src.backtest.direction_pair import select
from src.backtest.lower_turnover import SLIPPAGE_BPS, schedule, utc

FIRST_RUN = "fc21802c8ed1ed809f44501b4929e8943bafeb680d92869f7e2d80dd840bb3f2"
WINDOW_SET = {"earlier": OLDER["earlier"], "continuous": WINDOWS["continuous"],
              "joined": (OLDER["earlier"][0], WINDOWS["continuous"][1])}
BUDGETS = {"quarter_trail": .25, "half_trail": .5, "trail": 1.}


def join(earlier, later):
    # The overlap is December 2023, built from 5m bars vs 1m bars. Never splice disagreeing feeds.
    boundary = month(WINDOW_SET["continuous"][0])
    for feeds in (earlier, later):
        if any(not feed for group in feeds for feed in group.values()):
            raise ValueError("empty tape")
    for left, right in zip(earlier, later, strict=True):
        for sym in ("BTC", "ETH"):
            a, b = left[sym], right[sym]
            if max(a) >= boundary or min(b) >= boundary or any(a.get(t) != x for t, x in b.items() if t < boundary):
                raise ValueError(f"{sym} overlap mismatch")
            a.update(b)
    return earlier


def budget_window(prices, funding, bounds, monthly, reference_results=None):
    start, stop = map(month, bounds)
    overhead = monthly * (bounds[1] - bounds[0])
    trades, _ = schedule([], prices, start, stop)
    tape, rates = prices["BTC"], funding["BTC"]
    chosen, _, _ = select(trades["momentum"], tape, "direction")
    results = {}
    for name, size in {"direction": 1., **BUDGETS}.items():
        rule = "direction" if name == "direction" else "trail"
        plans = [plan(p, tape, rule)._replace(fraction=size) for p in chosen]
        results[name] = {mode: price(plans, tape, rates, mode) for mode in SLIPPAGE_BPS}
        for stats in results[name].values():
            stats["after_overhead"] = stats["measured_balance"] - overhead
        stress = results[name]["stress"]
        ranked = sorted(zip(plans, stress["fills"], strict=True), key=lambda v: -v[1]["net"])
        drop = {item.position.decision for item, row in ranked[:5] if row["net"] > 0}
        rest = [item for item in plans if item.position.decision not in drop]
        stress["net_without_best_five"] = price(rest, tape, rates, "stress", mark=False)["net"]
        if reference_results is not None and name in ("direction", "trail") and results[name] != reference_results[name]:
            raise ValueError(f"{name} changed since first experiment")
    return {"start": utc(start), "end_exclusive": utc(stop), "overhead": overhead, "results": results,
            "risk_flags": {k: screen(v["stress"], overhead) for k, v in results.items()}}


def run(original, inputs, prior, earlier, direction, first, out):
    hashes = json.loads(pinned(first / "evidence.json", FIRST_RUN))["hashes"]
    protocol = json.loads(pinned(first / "protocol.json", hashes["protocol"]))
    if protocol["direction_sha256"] != PREVIOUS:
        raise ValueError("wrong direction reference")
    old = json.loads(pinned(direction / "evidence.json", PREVIOUS))["hashes"]
    meta = json.loads(pinned(direction / "protocol.json", old["protocol"]))
    info, _ = reference(prior)
    sources = {**protocol["sources"], "scripts/check_btc_risk_budget.py": sha256(Path(__file__).read_bytes()).hexdigest()}
    for key, digest in sources.items():
        pinned(ROOT / key, digest)
    out.mkdir(parents=True, exist_ok=False)
    receipts = {"protocol": write(out / "protocol.json", {
        "id": "btc-budget-follow-up-v1", "first_run": FIRST_RUN, "sources": sources,
        "post_selection": True, "windows": WINDOW_SET, "trail_sizing": BUDGETS,
        "initial": protocol["initial"], "overhead_month": info["overhead_month"],
        "live_approved": False, "paper_approved": False})}
    early = load(earlier, meta["earlier_sha256"])
    recent = crypto(original, inputs, info["inputs"])
    for key, bounds in WINDOW_SET.items():
        previous = None
        if key == "joined":
            feeds = join(early, recent)
        else:
            previous = json.loads(pinned(first / (key + ".json"), hashes[key]))["results"]
            feeds = early if key == "earlier" else recent
        report = budget_window(*feeds, bounds, info["overhead_month"], previous)
        receipts[key] = write(out / (key + ".json"), report)
        print(key, {k: round(v["base"]["measured_balance"], 2) for k, v in report["results"].items()}, flush=True)
    for key, digest in sources.items():
        pinned(ROOT / key, digest)
    print("Evidence SHA-256:", write(out / "evidence.json", {
        "hashes": receipts, "live_approved": False, "paper_approved": False}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("original", "inputs", "prior", "earlier", "direction", "first", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
