"""Compare turnover and risk with and without the account-level brake."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from scripts import portfolio_extension as extension
from scripts import portfolio_mainnet as venue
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
from src.backtest.portfolio_breadth import HedgedWeek, orders, utc
from src.backtest.portfolio_intraday import POLICIES, PRIMARY, play, prepare
from src.backtest.portfolio_paths import replay
from src.backtest.shared_portfolio import CAPITAL, bills

PARENT = "e26e22831d858dac05c5d75fca661380a1ca22f2491d998cfb731a5ec280dea7"
FILES = ("scripts/portfolio_mainnet.py", "scripts/fetch_hyperliquid_replay_market.py",
         "src/backtest/portfolio_intraday.py", "scripts/run_portfolio_intraday.py")


def score(key, prices, rates, basket, start, end, months, parent=None, hourly=False):
    """Prior fixed controls and the new interventions see the same funding and cash ledger."""
    cohort = prepare(prices, basket, start, end)
    dates = bills(start, months) if months else ([extension.DEC] if start == extension.START else [])
    output = {"start": utc(start), "end_exclusive": utc(end), "months": months,
              "breadth": [state for _, _, state in cohort], "results": {}}
    old = parent[key] if parent else None
    if old:
        combined = []
        for (w, signals, state), prior in zip(cohort, old["states"], strict=True):
            if (state["original"] != prior["breadth"]
                    or {s: p["side"] for s, p in signals.items()} != prior["sides"]):
                raise ValueError("previous decision mismatch")
            combined.append((w, HedgedWeek(w, prices, rates, basket), orders(prior, "combined", 1.)))
        output["results"]["combined"] = old["results"]["combined"]
        output["results"]["combined_off"] = {}
    for label, mode in (("billed", "stress"), ("normal_net", "base")):
        if old:
            off = replay(combined, mode, dates[0], end, len(dates), True)
            off.pop("halted", None)
            off["return_pct"] = 100 * (off["balance"] / CAPITAL - 1)
            if not months:
                off["cagr"] = None
            prior_fills = old["results"]["combined"][label]["fills"]
            fields = ("signal", "exit_time", "symbol", "side", "reason")
            for a, b in zip(off["fills"], prior_fills, strict=True):
                if any(a[f] != b[f] for f in fields):
                    raise ValueError("disabling sizing changed signals or exit decisions")
            output["results"]["combined_off"][label] = off
        for name, policy in POLICIES.items():
            path = play(cohort, prices, rates, dates, end, months, policy, mode, hourly=hourly)
            if old and name in ("selected", "brake", "breadth"):
                prior = old["results"][name][label]
                verify(path, {**prior, "drawdown_pct": prior["dd_pct"]})
            output["results"].setdefault(name, {})[label] = path
    print(key, {k: round(v["billed"]["balance"], 2) for k, v in output["results"].items()}, flush=True)
    return output


def run(base, folder, market_pin, out):
    previous = base / "portfolio-breadth"
    parent = historical_files(previous / "verified-v1", PARENT)
    protocol = parent["protocol"]
    sources = {**protocol["sources"], **{n: sha256((ROOT / n).read_bytes()).hexdigest() for n in FILES}}
    for f, h in sources.items():
        pinned(ROOT / f, h)
    raw = venue.load(folder, market_pin)
    live, hourly, basket = venue.load_market(raw["market"])
    out.mkdir(exist_ok=False, parents=True)
    policy = {"id": "portfolio-intraday-v1", "parent": PARENT, "sources": sources, "market": market_pin,
              "capital": CAPITAL, "primary": PRIMARY, "cost": "stress", "windows": WINDOWS,
              "policies": {name: p._asdict() for name, p in POLICIES.items()}, "data_reused": True,
              "live_approved": False, "paper_approved": False}
    hashes = {"protocol": write(out / "protocol.json", policy)}

    def save(k, value):
        hashes[k] = write(out / (k + ".json"), value)

    save("depth", venue.summarize(raw["books"]))
    save("mainnet", score("mainnet", live, hourly, basket, venue.START, venue.END, None, hourly=True))
    meta = historical_files(base / "direction-pair/run-v1", PREVIOUS)
    info, _ = reference(base / "lower-turnover/run-v1")
    prices, rates = join(load(base / "direction-pair/earlier", meta["protocol"]["earlier_sha256"]),
                         crypto(base / "btc-entry-validation/data", base / "lower-turnover/inputs", info["inputs"]))
    prices["SOL"], rates["SOL"] = load_sol(base / "exit-protection/sol", SOL)
    spots = portfolio_spot_inputs.load(previous / "archives", protocol["spot"])
    for key, (left, right) in WINDOWS.items():
        save(key, score(key, prices, rates, spots, month(left), month(right), right - left, parent))
    ext = json.loads(pinned(previous / "verified-v1/evidence.json", PARENT))["extension"]
    lock = sha256((previous / "run-v1/protocol.json").read_bytes()).hexdigest()
    extension.extend(previous / "extension", ext, lock, prices, rates, spots)
    save("validation", score("validation", prices, rates, spots, extension.START, extension.STOP, None, parent))
    save("proxy", score("proxy", prices, rates, spots, venue.START, venue.END, None))
    for f, h in sources.items():
        pinned(ROOT / f, h)
    print("Evidence:", write(out / "evidence.json", {"hashes": hashes, "live_approved": False,
                                                     "paper_approved": False}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("market_pin")
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
