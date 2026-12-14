"""Offline, pinned research on stock gaps, seven-day momentum, a hedged spread and a volatility gate."""
from argparse import ArgumentParser
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from scripts.entry_validation_data import YEARS, month
from scripts.replay_pressure_equity import MONTHLY_COST
from scripts.run_entry_validation import write
from scripts.turnover_inputs import crypto, stocks
from src.backtest.entry_validation import MAX_DRAWDOWN, MIN_DAYS, MIN_FACTOR, MIN_TRADES
from src.backtest.lower_turnover import (
    CAPITAL, FEE_BPS, HALF_SPREAD, Position, RULES, SLIPPAGE_BPS, STEP, STOCK_BPS,
    compare, regime_effect, schedule, simulate, utc,
)

ROOT = Path(__file__).resolve().parents[1]
PINS = ("scripts/run_turnover_study.py", "scripts/capture_gap_sessions.py", "scripts/turnover_inputs.py",
        "scripts/entry_validation_data.py", "scripts/pressure_bars.py", "scripts/run_entry_validation.py",
        "scripts/replay_pressure_equity.py", "src/backtest/lower_turnover.py", "src/backtest/entry_validation.py",
        "src/backtest/pressure_shadow.py", "src/backtest/momentum_short_costs.py", "src/backtest/paper_execution_cost.py")
WINDOWS = {str(y): (y * 12, y * 12 + (11 if y == 2026 else 12)) for y in YEARS}
WINDOWS["continuous"] = (2024 * 12, 2026 * 12 + 11)


def plan(hashes):
    return {"protocol": "lower-turnover-v1", "windows_months": WINDOWS, "strategies": RULES, "inputs": hashes,
            "sources": {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in PINS},
            "initial_per_strategy": CAPITAL, "gross_at_entry": 1, "stock_bps_per_side": STOCK_BPS,
            "crypto_impact_bps_per_side": SLIPPAGE_BPS, "half_spread": HALF_SPREAD, "fee_bps": FEE_BPS,
            "overhead_month": MONTHLY_COST, "live_approved": False, "paper_approved": False,
            "evidence": "historical simulation only; all periods reused, no optimization or promotion"}


def screen(stats, overhead):
    factor = stats["profit_factor"]
    checks = {"sample": stats["trades"] >= MIN_TRADES and len({x["signal"][:10] for x in stats["fills"]}) >= MIN_DAYS,
              "net_after_costs": stats["net"] > overhead,
              "profit_factor": factor > MIN_FACTOR if factor is not None else stats["wins"] > 0,
              "drawdown": stats["drawdown_bound_pct"] < MAX_DRAWDOWN,
              "concentration": stats["net_without_best_five"] > overhead}
    return [key for key, passed in checks.items() if not passed]


def window(sessions, prices, funding, left, right):
    start, end = month(left), month(right)
    overhead = (right - left) * MONTHLY_COST
    trades, coverage = schedule(sessions, prices, start, end)
    results = {rule: compare(positions, prices, funding, overhead) for rule, positions in trades.items()}
    effects = {m: regime_effect(results["momentum"][m], results["volatility"][m]) for m in SLIPPAGE_BPS}
    hold = Position(start, start + STEP, end - STEP, {"BTC": 1.}, {})
    baseline = {m: simulate([hold], prices, funding, m) for m in SLIPPAGE_BPS}
    return {"start": utc(start), "end_exclusive": utc(end), "coverage": coverage, "results": results,
            "cash": CAPITAL, "btc_perp_hold": baseline, "filter_effect": effects, "overhead": overhead,
            "risk_flags": {r: screen(v["stress"], overhead) for r, v in results.items()}}


def run(original, inputs, hashes, out):
    out.mkdir(parents=True, exist_ok=False)
    protocol = plan(hashes)
    evidence = {"protocol": write(out / "protocol.json", protocol)}
    sessions, equities = stocks(inputs, hashes["stocks"])
    prices, funding = crypto(original, inputs, hashes)
    prices.update(equities)
    counts = Counter(datetime.fromtimestamp(s.start / 1000, UTC).year for s in sessions)
    print("Stock calendar (including warmup):", dict(counts), flush=True)
    for key, (left, right) in WINDOWS.items():
        result = window(sessions, prices, funding, left, right)
        evidence[key] = write(out / f"{key}.json", result)
        print(key, {k: (x["base"]["trades"], round(x["base"]["measured_balance"], 2),
                        round(x["stress"]["measured_balance"], 2)) for k, x in result["results"].items()}, flush=True)
    if protocol != plan(hashes):
        raise ValueError("source changed during scoring")
    digest = write(out / "evidence.json", {"hashes": evidence, "live_approved": False, "paper_approved": False})
    print("Evidence SHA-256:", digest)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for k in ("original", "inputs", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    for k in ("original", "eth", "stocks"):
        parser.add_argument("--" + k + "-sha", required=True)
    args = parser.parse_args()
    run(args.original, args.inputs, {"original": args.original_sha, "eth": args.eth_sha, "stocks": args.stocks_sha},
        args.out)
