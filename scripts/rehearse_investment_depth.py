"""Read-only Hyperliquid L2 rehearsal: no account data, signer, or order endpoint."""
from argparse import ArgumentParser
from decimal import Decimal, ROUND_DOWN
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

from scripts.portfolio_mainnet import books, depth, sweep
from scripts.run_entry_validation import write
from src.backtest.exit_protection import COSTS
from src.backtest.portfolio_breadth import TILT
from src.backtest.shared_portfolio import CAPITAL, FEE, SYMBOLS, utc

COUNT = 10
FRACTION = Decimal(str(FEE))
BP = Decimal(10000)


def quote(first, second, capital=CAPITAL):
    coin = first["book"]["coin"]
    if (coin != second["book"]["coin"] or second["sent"] < first["received"]
            or not 0 < second["book"]["time"] - first["book"]["time"] <= 5000):
        raise ValueError("unpaired quotes")
    bids, asks = depth(first)
    later_bids, later_asks = depth(second)
    mid = (bids[0][0] + asks[0][0]) / 2
    budget = Decimal(str(capital)) * Decimal(str(TILT[coin]))
    tick = Decimal(1) / COSTS[coin][1]
    # Reserve the entry fee and four basis points of impact before seeing the next book.
    qty = (budget / (asks[0][0] * (1 + FRACTION) * Decimal("1.0004"))).quantize(tick, rounding=ROUND_DOWN)
    if qty <= 0 or qty * bids[0][0] < 10:
        raise ValueError("below rehearsal minimum")
    buy, sell = sweep(asks, qty), sweep(bids, qty)
    later_buy, later_sell = sweep(later_asks, qty), sweep(later_bids, qty)
    delay = second["book"]["time"] - first["book"]["time"]
    worst = max(later_buy - mid, mid - later_sell) * BP / mid
    expected = 4 + Decimal(str(COSTS[coin][0])) * BP / mid
    within_cash = max(buy, sell, later_buy, later_sell) * qty * (1 + FRACTION) <= budget
    return {"coin": coin, "budget": float(budget), "quantity": float(qty), "delay_ms": delay,
            "round_trip_bp": float((buy - sell + (buy + sell) * FRACTION) * BP / mid),
            "worst_side_bp": float(worst), "model_side_bp": float(expected),
            "cash_ok": within_cash, "inside_model": worst <= expected and within_cash}


def summarize(records):
    if len(records) != COUNT * len(SYMBOLS):
        raise ValueError("incomplete sample")
    groups = {s: [] for s in SYMBOLS}
    prior = {}
    for first, second in records:
        row = quote(first, second)
        s = row["coin"]
        if first["book"]["time"] <= prior.get(s, 0):
            raise ValueError("overlapping samples")
        prior[s] = second["book"]["time"]
        groups[s].append(row)
    if any(len(rows) != COUNT for rows in groups.values()):
        raise ValueError("unbalanced sample")
    stats = {s: {"budget": rows[0]["budget"], "pairs": len(rows),
                 "inside_model": sum(r["inside_model"] for r in rows),
                 "over_budget": sum(not r["cash_ok"] for r in rows),
                 "round_trip_bp": mean(r["round_trip_bp"] for r in rows),
                 "worst_side_bp": max(r["worst_side_bp"] for r in rows),
                 "median_delay_ms": median(r["delay_ms"] for r in rows)}
             for s, rows in groups.items()}
    return {"orders_sent": 0, "live_approved": False, "venue": "Hyperliquid mainnet",
            "start": utc(min(a["sent"] for a, _ in records)), "end": utc(max(b["received"] for _, b in records)),
            "instruments": stats}


def run(path, capture=False):
    if capture:
        write(path, books(COUNT))
    raw = path.read_bytes()
    return {**summarize(json.loads(raw)), "sha256": sha256(raw).hexdigest()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--capture", action="store_true", help="Write new paired public books, never overwrite")
    print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False, sort_keys=True))
