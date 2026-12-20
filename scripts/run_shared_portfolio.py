"""Offline single-capital comparison with precommitted policies and pinned independent controls."""
from argparse import ArgumentParser
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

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
from src.backtest.exit_protection import compare, schedule_exit, signal
from src.backtest.shared_portfolio import (
    CAPITAL, DAY, HALT, MONTHLY, POLICIES, SELECTED, SOFT, TARGET, WEEK,
    bills, history, opportunities, play, utc,
)

PARENT = "6d13390b72a21d4d43a3006f570c64391a96724cfd3925c2cbaff5529d9bbb52"
WINDOWS = ("continuous", "joined", "earlier", "2026")
FILES = ("scripts/run_shared_portfolio.py", "src/backtest/shared_portfolio.py")


def controls(prices, rates, cohort, prior, period, cost):
    results = {}
    for s, rule in SELECTED.items():
        old = prior[f"{s}-{period}"]
        if cost != old["overhead"]:
            raise ValueError("cost mismatch")
        plans = [schedule_exit(signal(prices[s], w, s), prices[s], rule)
                 for w, signals, _ in cohort if s in signals]
        control = compare(plans, prices[s], rates[s], s, cost)
        if control != old["results"][rule]:
            raise ValueError(f"standalone ledger drift: {s}")
        results[s] = control
        if s != "SOL":
            half = [p._replace(fraction=.5) for p in plans]
            results[s + "_half"] = compare(half, prices[s], rates[s], s, cost)
    return results


def window(prices, rates, period, prior):
    a, b = PERIODS[period]
    start, end = month(a), month(b)
    dates = bills(start, b - a)
    cohort = [(w, *opportunities(w, history(prices, w))) for w in range(start, end - WEEK + 1, DAY)
              if datetime.fromtimestamp(w / 1000, UTC).weekday() == 0]
    singles = controls(prices, rates, cohort, prior, period, len(dates) * MONTHLY)
    results = {}
    for policy in POLICIES:
        paths = {}
        for scenario, mode, fees in (("base", "base", []), ("stress", "stress", []),
                                     ("billed", "stress", dates)):
            paths[scenario] = play(prices, rates, cohort, policy, mode, fees, end)
        # Omit whole positive weeks, not individual correlated legs, then re-size from scratch.
        ranked = sorted(paths["stress"]["weeks"], key=lambda row: -row["net"])
        removed = {row["week"] for row in ranked[:5] if row["net"] > 0}
        omit = {w for w, _, _ in cohort if utc(w) in removed}
        reduced = play(prices, rates, cohort, policy, "stress", dates, end, omit)
        paths["excluded"] = {"weeks": sorted(removed), "balance": reduced["balance"],
                             "drawdown_pct": reduced["drawdown_pct"], "halted": reduced["halted"]}
        results[policy] = paths
        print(period, policy, *(round(paths[key]["balance"], 2) for key in ("base", "stress", "billed")),
              "DD", round(paths["billed"]["drawdown_pct"], 2), flush=True)
    return {"start": utc(start), "end_exclusive": utc(end), "months": len(dates), "results": results,
            "singles": singles, "signals": [{"week": utc(w), "pairs": pairs,
                                             "sides": {s: v["side"] for s, v in sig.items()}}
                                            for w, sig, pairs in cohort]}


def run(original, inputs, prior, earlier, direction, sol, parent, out):
    old = historical_files(parent, PARENT)
    sources = {**old["protocol"]["sources"], **{f: sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}}
    for name, digest in sources.items():
        pinned(ROOT / name, digest)
    info, _ = reference(prior)
    previous = historical_files(direction, PREVIOUS)
    if info["overhead_month"] != MONTHLY or old["protocol"]["initial"] != CAPITAL:
        raise ValueError("incompatible control")
    plan = {"id": "shared-portfolio-v1", "sources": sources, "initial": CAPITAL, "parent": PARENT,
            "policies": POLICIES, "weekly_risk": TARGET, "soft": SOFT, "halt": HALT,
            "monthly": MONTHLY, "windows": {k: PERIODS[k] for k in WINDOWS},
            "base": "same trading costs as prior, before hosting", "stress": "4 bps impact before hosting",
            "billed": "stress plus one monthly hosting bill paid in advance from shared capital",
            "excluded": "replay billed without best five positive stressed weeks",
            "selection": "retrospective prior leaders, not an independent validation",
            "paper_approved": False, "live_approved": False}
    out.mkdir(parents=True, exist_ok=False)
    hashes = {"protocol": write(out / "protocol.json", plan)}
    prices, rates = join(load(earlier, previous["protocol"]["earlier_sha256"]), crypto(original, inputs, info["inputs"]))
    prices["SOL"], rates["SOL"] = load_sol(sol, SOL)
    if not prices["BTC"].keys() == prices["ETH"].keys() == prices["SOL"].keys():
        raise ValueError("incomplete dates")
    for period in WINDOWS:
        result = window(prices, rates, period, old)
        hashes[period] = write(out / (period + ".json"), result)
    for name, digest in sources.items():
        pinned(ROOT / name, digest)
    print("Evidence:", write(out / "evidence.json", {"hashes": hashes, "live_approved": False, "paper_approved": False}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("original", "inputs", "prior", "earlier", "direction", "sol", "parent", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
