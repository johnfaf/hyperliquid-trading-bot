"""One fixed historical BTC experiment. No credentials, network, order interfaces or forward ledgers."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
from statistics import mean

from scripts.entry_validation_data import YEARS, load_year
from scripts.replay_pressure_equity import HALF_SPREAD, MONTHLY_COST, candle_decision, candle_fill
from src.backtest.entry_validation import (
    MAX_DRAWDOWN, MIN_DAYS, MIN_FACTOR, MIN_TRADES, RULES, Trade, evaluate, nominate, reserve, score, signals,
)
from src.backtest.momentum_short_costs import FEE_BPS, MAKER_FEE, MINUTE, SLIPPAGE_BPS
from src.backtest.pressure_shadow import CAPITAL, account, grid, utc

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("scripts/run_entry_validation.py", "scripts/entry_validation_data.py", "scripts/pressure_bars.py",
           "scripts/replay_pressure_equity.py", "src/backtest/entry_validation.py", "src/backtest/pressure_shadow.py",
           "src/backtest/candle_entry_replay.py", "src/backtest/candle_exit_replay.py",
           "src/backtest/momentum_short_costs.py", "src/backtest/paper_execution_cost.py")


def freeze(digest):
    return {"protocol": "btc-entry-screen-v1", "archives_sha256": digest,
            "sources": {k: sha256((ROOT / k).read_bytes()).hexdigest() for k in SOURCES},
            "years": {"2024": "discovery", "2025": "historical check", "2026": "reused through November"},
            "rules": RULES, "nomination": "highest 2024 stressed net passing all checks, otherwise cash",
            "min_trades": MIN_TRADES, "min_days": MIN_DAYS, "min_factor_exclusive": MIN_FACTOR,
            "max_adverse_pct_exclusive": MAX_DRAWDOWN, "monthly_usd": MONTHLY_COST,
            "initial_usd": CAPITAL, "half_spread": HALF_SPREAD, "maker_bps": MAKER_FEE,
            "taker_bps": FEE_BPS, "impact_bps": SLIPPAGE_BPS, "live_approved": False, "paper_approved": False}


def write(path, data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii") + b"\n"
    with path.open("xb") as fp:
        fp.write(raw)
    return sha256(raw).hexdigest()


def pressure_test(bars, trades, taker, mode):
    """Attribute the passive vs aggressive gap on every signal, never trade on future fill status."""
    groups = defaultdict(list)
    entries = []
    balance = CAPITAL
    for trade, control in zip(trades, taker["fills"], strict=True):
        t = trade.t
        if control["signal"] != utc(t):
            raise ValueError("unmatched pressure cohort")
        result = candle_fill(bars, t, candle_decision(bars, t), balance, mode, False)
        state = result["state"]
        if state not in ("priced", "expired", "post_rejected"):
            raise ValueError(f"unmeasured passive order: {state}")
        close = bars[trade.exit].open
        # The second interval begins only after the simulated order has expired.
        groups[state].append((1e4 * (1 - close / bars[trade.entry].open),
                              1e4 * (1 - close / bars[trade.entry + MINUTE].open)))
        entries.append((t, result))
        if state == "priced":
            balance += result["net"]
    summary = account(entries)
    paired = list(zip(entries, taker["fills"], strict=True))
    kept = fsum(other["net"] for (_, row), other in paired if row["state"] == "priced")
    summary.update(selection_usd=kept - taker["net"], execution_and_sizing_usd=summary["net"] - kept,
                   lift_usd=summary["net"] - taker["net"],
                   groups={k: {"n": len(v), "gross_short_bps": mean(x for x, _ in v),
                               "after_expiry_short_bps": mean(y for _, y in v)} for k, v in groups.items()})
    return summary


def study(series, start, end, months):
    bars = series["btc"]

    def candidates():
        for t in grid(start, end):
            choice = candle_decision(bars, t)
            if choice["state"] == "missing_filter":
                raise ValueError("missing pressure data")
            yield t, signals(series, t, choice["state"] == "post")

    allocated, counts = reserve(candidates(), end)
    hold = Trade(start, start + MINUTE, end - MINUTE, 1)
    passive = evaluate(series, [hold], "stress", HALF_SPREAD)
    benchmark = passive["return_pct"] / max(passive["adverse_pct"], .01)
    overhead = MONTHLY_COST * months
    results = {rule: score(series, trades, HALF_SPREAD, overhead, benchmark) for rule, trades in allocated.items()}
    legacy = {m: pressure_test(bars, allocated["pressure_short"], results["pressure_short"][m], m)
              for m in SLIPPAGE_BPS}
    return {"start": utc(start), "end_exclusive": utc(end), "overhead": overhead, "cash": CAPITAL,
            "reservations": counts, "passive_btc": passive, "pressure_maker": legacy, "rules": results}


def run(folder, digest, out):
    out.mkdir(parents=True, exist_ok=False)
    protocol = freeze(digest)
    hashes = {"protocol": write(out / "protocol.json", protocol)}
    nominee = None
    failed = {}
    for year in YEARS:
        series, start, end = load_year(folder, digest, year)
        report = study(series, start, end, 11 if year == 2026 else 12)
        del series
        hashes[str(year)] = write(out / f"{year}.json", report)
        if year == YEARS[0]:
            nominee = nominate(report["rules"])
            # Persist the sole candidate before requesting the next historical window.
            hashes["decision"] = write(out / "decision.json", {"nominee": nominee, "evidence": dict(hashes)})
        if nominee != "cash":
            failed[str(year)] = report["rules"][nominee]["failed"]
        print(year, "complete;", "nominee:", nominee, flush=True)
    if freeze(digest) != protocol:
        raise ValueError("protocol changed during replay")
    verdict = "cash" if nominee == "cash" or any(failed.values()) else "needs_independent_forward_test"
    result = {"nominee": nominee, "failed": failed, "verdict": verdict, "hashes": hashes,
              "live_approved": False, "paper_approved": False}
    print("Verdict:", verdict, "SHA256:", write(out / "verdict.json", result))
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.archives, args.digest, args.out)
