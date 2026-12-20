"""Pinned BTC/ETH/SOL investment study. No trading or account access."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from scripts import recovery_mainnet
from scripts.entry_validation_data import month
from scripts.run_entry_validation import write
from scripts.run_exit_protection import historical_files
from scripts.run_portfolio_recovery import COSTS, NATIVE
from scripts.run_portfolio_regime import history, snapshot
from scripts.run_portfolio_walk import WINDOWS, verify
from scripts.run_turnover_study import ROOT
from scripts.turnover_inputs import pinned
from src.backtest.exit_protection import DAY, WEEK
from src.backtest.portfolio_investment import ARMS, BUDGET, CONTROL, LOOKBACK, MIN_ACTIVE, PRIMARY, TIGHT, decide
from src.backtest.portfolio_paths import evaluate, metrics, replay, sample_index, stress_paths
from src.backtest.portfolio_regime import RegimeWeek, observe
from src.backtest.shared_portfolio import CAPITAL, FEE, utc

PARENT = "e689744b8c8fba88674b27fbaa08cee4302007cac2d12db516d3ab1ad9e355f9"
FILES = ("scripts/run_investment_study.py", "src/backtest/portfolio_investment.py")


def walk(tapes, start, end):
    history_rows, decisions = [], {}
    for w in range(start + (4 * DAY - start) % WEEK, end - WEEK + 1, WEEK):
        state = snapshot(w, *tapes)
        row = decide(w, tapes[0], state, history_rows)
        # The label is only appended after all this week's orders have been frozen.
        market = RegimeWeek(w, *tapes)
        _, high, low = evaluate(market, row["legs"][CONTROL], CAPITAL, "stress")
        dd = metrics(CAPITAL, high, low)[3]
        ratio = dd / row["base_heat"] if row["base_heat"] else None
        history_rows.append((w, ratio))
        decisions[w] = {**row, "observed_dd": dd}
    return decisions


def forecast_check(decisions):
    rows = [r for r in decisions.values() if r["base_heat"] and r["samples"] >= MIN_ACTIVE]
    def bucket(alert, breach):
        return sum((r["forecast"] > BUDGET) == alert and (r["observed_dd"] > BUDGET) == breach for r in rows)
    return {"weeks": len(rows), "caught": bucket(True, True), "missed": bucket(False, True),
            "false_alarms": bucket(True, False), "clear": bucket(False, False)}


def compare(key, prior, decisions, markets, start, end, months):
    results = {}
    for label, (mode, fee) in COSTS.items():
        books = markets(fee)
        for arm in ARMS:
            rows = [(w, market, decisions[w]["legs"][arm]) for w, market in books.items()]
            path = replay(rows, mode, start, end, months or 1, bool(months))
            if not months:
                path["cagr"] = None
            if arm in (CONTROL, "combined_off"):
                ref = prior[key]["results"][arm][label]
                verify(path, {**ref, "drawdown_pct": ref["dd_pct"]})
            results.setdefault(arm, {})[label] = path
    print(key, {a: (round(v["billed"]["balance"], 2), round(v["billed"]["dd_pct"], 2))
                for a, v in results.items()}, flush=True)
    return {"start": utc(start), "end_exclusive": utc(end), "months": months, "results": results}


def simulate(base, out, prior):
    native = json.loads(pinned(base / "portfolio-recovery/native.json", NATIVE))
    warm = native["warm"]
    w = warm["w"]
    prices, rates, spots = recovery_mainnet.warm(warm)
    state = observe(w, prices, rates, spots, hourly=True)
    # Cold start on a different venue, never fit on the execution week.
    decisions = {w: decide(w, prices, state, [])}
    source = recovery_mainnet.complete(warm, native["elapsed"], FEE)

    def native_market(fee):
        return {w: RegimeWeek(w, source.prices, source.rates, source.spot, hourly=True, fee=fee)}

    venue = compare("mainnet", prior, decisions, native_market, w, w + WEEK, None)
    hashes = {"mainnet": write(out / "mainnet.json", venue)}
    tapes = history(base)
    decisions = walk(tapes, *map(month, WINDOWS["joined"]))
    hashes["decisions"] = write(out / "decisions.json", {"validation": forecast_check(decisions), "weeks": decisions})
    for key, (left, right) in WINDOWS.items():
        start, end = month(left), month(right)

        def markets(fee, start=start, end=end):
            return {t: RegimeWeek(t, *tapes, fee=fee) for t in decisions if start <= t <= end - WEEK}

        result = compare(key, prior, decisions, markets, start, end, right - left)
        if key == "joined":
            idx = sample_index(len(decisions))
            books = markets(FEE)
            stress = {}
            for arm in ARMS:
                factors = []
                for t, market in books.items():
                    _, high, low = evaluate(market, decisions[t]["legs"][arm], CAPITAL, "stress")
                    factors.append(metrics(CAPITAL, high, low))
                stress[arm] = stress_paths(factors, idx, right - left)
            hashes["bootstrap"] = write(out / "bootstrap.json", stress)
        hashes[key] = write(out / (key + ".json"), result)
    return hashes


def run(base, out):
    prior = historical_files(base / "portfolio-regime/run-v2", PARENT)
    sources = {**prior["protocol"]["sources"], **{f: sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}}
    for name, digest in sources.items():
        pinned(ROOT / name, digest)
    out.mkdir(parents=True, exist_ok=False)
    policy = {"id": "portfolio-investment-v1", "sources": sources, "parent": PARENT, "native": NATIVE,
              "capital": CAPITAL, "primary": PRIMARY, "arms": ARMS, "costs": COSTS, "windows": WINDOWS,
              "lookback": LOOKBACK, "min_active": MIN_ACTIVE, "risk_budgets": [BUDGET, TIGHT],
              "data_reused": True, "live_approved": False, "paper_approved": False}
    hashes = {"protocol": write(out / "protocol.json", policy)}
    hashes.update(simulate(base, out, prior))
    for name, digest in sources.items():
        pinned(ROOT / name, digest)
    print("Evidence:", write(out / "evidence.json", {"hashes": hashes, "live_approved": False,
                                                     "paper_approved": False}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("base", "out"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
