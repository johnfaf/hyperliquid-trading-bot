"""Reproduce the prior $10k run, then apply fixed BTC direction and pair-entry overlays offline."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from scripts.earlier_pair_inputs import load
from scripts.entry_validation_data import month
from scripts.run_entry_validation import write
from scripts.run_turnover_study import PINS, ROOT, WINDOWS, screen
from scripts.turnover_inputs import crypto, pinned
from src.backtest.direction_pair import EFFICIENCY, EXTREME_Z, MAKER_FEE, THROUGH_BPS, overlay
from src.backtest.lower_turnover import CAPITAL, compare, schedule, utc

PRIOR = "13342d0d075baa6bc58492f82328431fc2212a4db3d1c48a4dbda22909685f4c"
OLDER = {"2022": (2022 * 12, 2023 * 12), "2023": (2023 * 12, 2024 * 12),
         "earlier": (2022 * 12, 2024 * 12)}
SOURCES = (*PINS, "scripts/earlier_pair_inputs.py", "scripts/run_direction_pair.py",
           "src/backtest/direction_pair.py")
VARIANTS = {"direction": ("momentum", "direction", False),
            "wider": ("pair", "wider", False),
            "passive": ("pair", None, True),
            "combined": ("pair", "wider", True)}


def protocol(earlier_digest):
    return {"id": "direction-pair-v1", "prior_sha256": PRIOR, "earlier_sha256": earlier_digest,
            "sources": {key: sha256((ROOT / key).read_bytes()).hexdigest() for key in SOURCES},
            "initial": CAPITAL, "matched_windows": WINDOWS, "additional_windows": OLDER,
            "variants": VARIANTS, "efficiency": EFFICIENCY, "minimum_abs_z": EXTREME_Z,
            "maker_fee_bps": MAKER_FEE, "through_bps": THROUGH_BPS,
            "evidence": "reused historical data, earlier retrospective check; no optimization or promotion",
            "paper_approved": False, "live_approved": False}


def reference(path):
    evidence = json.loads(pinned(path / "evidence.json", PRIOR))
    data = {key: json.loads(pinned(path / (key + ".json"), digest))
            for key, digest in evidence["hashes"].items()}
    info = data.pop("protocol")
    for name, digest in info["sources"].items():
        pinned(ROOT / name, digest)
    if info["initial_per_strategy"] != CAPITAL or set(data) != set(WINDOWS):
        raise ValueError("unrecognized historical comparison")
    return info, data


def verify_arms(replay, previous):
    for arm in ("momentum", "pair"):
        # Normalize Python tuples to their JSON ledger representation.
        if json.loads(json.dumps(replay[arm], allow_nan=False)) != previous["results"][arm]:
            raise ValueError(f"{arm} diverged from the original trade ledger")


def run_window(prices, funding, bounds, monthly, previous=None):
    left, right = bounds
    start, stop = month(left), month(right)
    overhead = monthly * (right - left)
    trades, coverage = schedule([], prices, start, stop)
    results = {key: compare(trades[key], prices, funding, overhead) for key in ("momentum", "pair")}
    if previous is not None:
        verify_arms(results, previous)
    for key, (base, rule, passive) in VARIANTS.items():
        results[key] = overlay(trades[base], results[base], prices, funding, overhead, rule=rule, passive=passive)
    return {"start": utc(start), "end_exclusive": utc(stop), "prior_reproduced": previous is not None,
            "overhead": overhead, "coverage": coverage, "results": results,
            "risk_flags": {k: screen(v["stress"], overhead) for k, v in results.items()}}


def run(original, inputs, prior, earlier, earlier_digest, out):
    out.mkdir(parents=True, exist_ok=False)
    plan = protocol(earlier_digest)
    hashes = {"protocol": write(out / "protocol.json", plan)}
    info, prior_data = reference(prior)
    for group, loader, args in ((WINDOWS, crypto, (original, inputs, info["inputs"])),
                                (OLDER, load, (earlier, earlier_digest))):
        prices, funding = loader(*args)
        for key, bounds in group.items():
            report = run_window(prices, funding, bounds, info["overhead_month"], prior_data.get(key))
            hashes[key] = write(out / (key + ".json"), report)
            print(key, {k: round(v["base"]["measured_balance"], 2) for k, v in report["results"].items()}, flush=True)
        del prices, funding
    if plan != protocol(earlier_digest):
        raise ValueError("source changed during replay")
    digest = write(out / "evidence.json", {"hashes": hashes, "live_approved": False, "paper_approved": False})
    print("Evidence SHA-256:", digest)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("original", "inputs", "prior", "earlier", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--earlier-sha", required=True)
    args = parser.parse_args()
    run(args.original, args.inputs, args.prior, args.earlier, args.earlier_sha, args.out)
