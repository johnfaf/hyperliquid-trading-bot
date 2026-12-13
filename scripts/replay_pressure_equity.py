"""Compare an explicitly approximate perpetual candle model with sealed Hyperliquid books."""
from argparse import ArgumentParser
from calendar import monthrange
from datetime import datetime, UTC
import json
from pathlib import Path

from scripts.pressure_bars import START, load, ms
from scripts.replay_btc_momentum import GRID, LEFT, RIGHT, load as load_tape, paper_rows
from src.backtest.momentum_short_costs import (
    DAY, DELAY, DROP_BPS, FEE_BPS, HORIZON, MAKER_FEE, MINUTE, SLIPPAGE_BPS, passive_qty,
)
from src.backtest.pressure_shadow import CAPITAL, account, decide, grid, settle, utc

HALF_SPREAD = .50
MONTHLY_COST = 20.


def candle_decision(bars, t):
    # A minute close stands in for the original five-second midpoint cutoffs.
    start = bars[t - HORIZON - MINUTE].close
    before = bars[t - MINUTE].close
    if 1e4 * (1 - before / start) < DROP_BPS:
        return {"state": "no_decline"}
    minute = bars[t]
    if not minute.volume_usd:
        return {"state": "missing_filter"}
    sell = 1 - minute.taker_buy_usd / minute.volume_usd
    if sell < .60 or (1 - minute.close / before) * 1e4 < 2 or 2 * HALF_SPREAD * 1e4 > minute.close:
        return {"state": "skip"}
    return {"state": "post", "limit": minute.close + HALF_SPREAD}


def candle_fill(bars, t, decision, equity, mode, strict):
    if decision["state"] != "post":
        return decision
    limit = decision["limit"]
    if equity <= 0:
        return {"state": "insufficient_equity"}
    qty = passive_qty(limit, equity)
    if not qty:
        return {"state": "insufficient_equity"}
    attempt = bars[t + DELAY]
    if attempt.open - HALF_SPREAD >= limit:
        return {"state": "post_rejected"}
    test = attempt.close if strict else attempt.high
    if test - HALF_SPREAD <= limit * 1.0001:
        return {"state": "expired"}
    ask = bars[t + HORIZON].open + HALF_SPREAD
    slip = qty * ask * SLIPPAGE_BPS[mode] / 1e4
    fees = (qty * limit * MAKER_FEE + (qty * ask + slip) * FEE_BPS) / 1e4
    return {"state": "priced", "entry_minute": utc(t + DELAY), "exit": utc(t + HORIZON),
            "limit": limit, "quantity": qty, "exit_ask": ask, "slippage": slip,
            "fees": fees, "net": qty * (limit - ask) - slip - fees}


def replay(stamps, decision, fill):
    results = {}
    entries = [(t, decision(t)) for t in stamps]
    for mode in SLIPPAGE_BPS:
        equity = CAPITAL
        ledger = []
        for t, choice in entries:
            result = fill(t, choice, equity, mode)
            ledger.append((t, result))
            if result["state"] == "priced":
                equity += result["net"]
        results[mode] = account(ledger)
    return results


def proxy(bars, stamps, strict):
    return replay(stamps, lambda t: candle_decision(bars, t),
                  lambda t, d, e, m: candle_fill(bars, t, d, e, m, strict))


def run(args):
    bars, end = load(args.bars, args.digest)
    if end < RIGHT:
        raise ValueError("incomplete comparison window")
    stamps = [r["opened_ms"] for r in paper_rows(args.receipt)]
    frames, _ = load_tape(args.tape, args.tape_digest, stamps)
    actual = replay(GRID, lambda t: decide(frames.get, t), lambda t, d, e, m: settle(frames.get, t, d, e, m))
    dt = datetime.fromtimestamp(end / 1000, UTC)
    days = monthrange(dt.year, dt.month)[1]
    overhead = MONTHLY_COST * (dt.month - 1 + (end - ms(dt.replace(day=1, hour=0, minute=0))) / (DAY * days))
    tests = list(grid(ms(START), end - HORIZON))
    out = {"start": utc(ms(START)), "exclusive_end": utc(end), "last_mature_slot": utc(tests[-1]),
           "grid_size": len(tests), "verified_minutes_with_warmup": len(bars),
           "compounding_1x_usd": CAPITAL, "cash_balance": CAPITAL, "prorated_overhead_usd": overhead,
           "source": "Binance BTCUSDT USD-M 1m proxy, no observed spreads, depth or queue",
           "assumed_spread_usd": 2 * HALF_SPREAD, "bars_sha256": args.digest,
           "fees_bps": [MAKER_FEE, FEE_BPS], "exit_impact_bps": SLIPPAGE_BPS,
           "live_approved": False, "paper_approved": False, "ytd": {},
           "overlap": {"start": utc(LEFT), "exclusive_end": utc(RIGHT), "grid_size": len(GRID),
                       "books_sha256": args.tape_digest, "hyperliquid_sampled": actual}}
    for label, strict in (("high_cross", False), ("close_cross", True)):
        ytd = proxy(bars, tests, strict)
        overlap = proxy(bars, GRID, strict)
        for mode in SLIPPAGE_BPS:
            ytd[mode]["after_overhead"] = ytd[mode]["measured_balance"] - overhead
            real = {row["signal"] for row in actual[mode]["fills"]}
            approx = {row["signal"] for row in overlap[mode]["fills"]}
            overlap[mode]["common_fills"] = len(real & approx)
        out["ytd"][label] = ytd
        out["overlap"][label] = overlap
    return out


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("bars", "tape", "receipt", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--tape-digest", required=True)
    args = parser.parse_args()
    results = run(args)
    with args.out.open("x", encoding="ascii") as f:
        json.dump(results, f, indent=2, allow_nan=False)
    print(results["exclusive_end"], results["grid_size"])
