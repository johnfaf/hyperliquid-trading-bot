"""Public Hyperliquid mainnet market inputs only. No account, signing or submission interface."""
from argparse import ArgumentParser
from collections import defaultdict
from datetime import UTC, datetime
from decimal import Decimal, ROUND_DOWN
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median
from time import sleep, time

from scripts.fetch_hyperliquid_replay_market import HOUR, fetch_funding, post
from scripts.run_entry_validation import write
from src.backtest.exit_protection import BLOCK, COSTS, DAY, STEP, WEEK
from src.backtest.lower_turnover import Candle
from src.backtest.portfolio_breadth import BASKET, CAPITAL, SYMBOLS
from src.backtest.shared_portfolio import FEE

START = int(datetime(2026, 12, 7, tzinfo=UTC).timestamp() * 1000)
END = START + WEEK
INTERVALS = {"5m": STEP, "4h": BLOCK, "1d": DAY}


def bars(raw, symbol, interval, start, end):
    step = INTERVALS[interval]
    tape = {}
    for t, row in zip(range(start, end, step), raw, strict=True):
        bar = Candle(*(float(row[key]) for key in "ohlc"))
        if (row["s"] != symbol or row["i"] != interval or row["t"] != t or row["T"] != t + step - 1
                or not all(map(isfinite, bar))
                or not 0 < bar.low <= min(bar.close, bar.open) <= max(bar.close, bar.open) <= bar.high):
            raise ValueError(f"invalid {symbol} {interval} bar at {t}")
        tape[t] = bar
    return tape


def snapshot(symbol, interval, start, end):
    raw = post({"type": "candleSnapshot", "req": {"coin": symbol, "interval": interval,
                "startTime": start, "endTime": end - 1}})
    bars(raw, symbol, interval, start, end)
    return raw


def load_market(data):
    prices, rates, basket = {}, {}, {}
    for s in SYMBOLS:
        warm = bars(data[s]["history"], s, "4h", START - 31 * DAY, START)
        # Match the weekly signal's convention: a close is indexed by the
        # opening time of the last five-minute candle of its block.
        prices[s] = {t + BLOCK - STEP: bar for t, bar in warm.items()}
        prices[s].update(bars(data[s]["bars"], s, "5m", START, END))
        rates[s] = {int(t): rate for t, rate in data[s]["funding"].items()}
        if (sorted(rates[s]) != list(range(START, END, HOUR))
                or not all(isfinite(x) and abs(x) <= .1 for x in rates[s].values())):
            raise ValueError("missing or invalid hourly funding")
    for s in BASKET:
        basket[s] = bars(data[s], s, "1d", START - 33 * DAY, START)
    return prices, rates, basket


def market():
    if int(time() * 1000) < END:
        raise ValueError("week incomplete")
    data = {s: snapshot(s, "1d", START - 33 * DAY, START) for s in BASKET}
    for s in SYMBOLS:
        data[s] = {"bars": snapshot(s, "5m", START, END),
                   "history": snapshot(s, "4h", START - 31 * DAY, START),
                   "funding": {str(t): r for t, (_, r) in fetch_funding(s, START, END).items()}}
    load_market(data)
    return data


def depth(record):
    raw = record["book"]
    lag = record["received"] - record["sent"]
    if (raw["coin"] not in SYMBOLS or not 0 <= lag <= 5000
            or not -1000 <= record["received"] - raw["time"] <= 5000):
        raise ValueError("stale quote")
    result = []
    for sign, side in zip((-1, 1), raw["levels"], strict=True):
        levels = [(Decimal(x["px"]), Decimal(x["sz"])) for x in side]
        if not levels or any(not x.is_finite() or x <= 0 for level in levels for x in level):
            raise ValueError("invalid book")
        if any(sign * (p[0] - q[0]) >= 0 for p, q in zip(levels, levels[1:])):
            raise ValueError("misordered book")
        result.append(levels)
    if result[0][0][0] >= result[1][0][0]:
        raise ValueError("crossed book")
    return result


def sweep(levels, qty):
    remaining, total = qty, Decimal(0)
    for price, size in levels:
        take = min(remaining, size)
        total += price * take
        remaining -= take
        if remaining == 0:
            return total / qty
    raise ValueError("inadequate visible depth")


def impact(first, second):
    """Hold decision quantity fixed. The second snapshot is not a fill."""
    s = first["book"]["coin"]
    if (s != second["book"]["coin"] or second["sent"] < first["received"]
            or second["book"]["time"] <= first["book"]["time"]):
        raise ValueError("unpaired books")
    bids, asks = depth(first)
    later_bids, later_asks = depth(second)
    mid = (bids[0][0] + asks[0][0]) / 2
    tick = Decimal(1) / COSTS[s][1]
    qty = (Decimal(CAPITAL) / 3 / (asks[0][0] * Decimal("1.005"))).quantize(tick, rounding=ROUND_DOWN)
    buy, sell = sweep(asks, qty), sweep(bids, qty)
    if float(qty * buy) * (1 + FEE) > CAPITAL / 3:
        raise ValueError("over allocation")
    return {"coin": s, "notional": float(qty * mid),
            "spread_bp": float(10000 * (asks[0][0] - bids[0][0]) / mid),
            "round_trip_bp": float(10000 * (buy - sell) / mid) + 20000 * FEE,
            "later_buy_bp": float(10000 * (sweep(later_asks, qty) / mid - 1)),
            "later_sell_bp": float(10000 * (1 - sweep(later_bids, qty) / mid)),
            "delay_ms": second["book"]["time"] - first["book"]["time"]}


def summarize(records):
    grouped = defaultdict(list)
    for first, second in records:
        row = impact(first, second)
        grouped[row["coin"]].append(row)
    if set(grouped) != set(SYMBOLS) or len({len(v) for v in grouped.values()}) != 1:
        raise ValueError("unbalanced samples")
    return {s: {"pairs": len(rows), "average_round_trip_bp": mean(r["round_trip_bp"] for r in rows),
                "median_spread_bp": median(r["spread_bp"] for r in rows),
                "mean_notional": mean(r["notional"] for r in rows),
                "median_delay_ms": median(r["delay_ms"] for r in rows),
                "worst_delayed_side_bp": max(max(r["later_buy_bp"], r["later_sell_bp"]) for r in rows)}
            for s, rows in grouped.items()}


def books(count):
    assets = {r["name"]: r["szDecimals"] for r in post({"type": "meta"})["universe"]
              if not r.get("isDelisted")}
    if any(10 ** assets[s] != COSTS[s][1] for s in SYMBOLS):
        raise ValueError("size increment changed")

    def sample(s):
        sent = int(time() * 1000)
        raw = post({"type": "l2Book", "coin": s})
        if raw["coin"] != s:
            raise ValueError("wrong book")
        return {"sent": sent, "received": int(time() * 1000), "book": raw}

    records = []
    for _ in range(count):
        for s in SYMBOLS:
            first = sample(s)
            sleep(.5)
            pair = (first, sample(s))
            impact(*pair)
            records.append(pair)
    return records


def load(folder, digest):
    def checked(path, expected):
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError("changed market input")
        return json.loads(raw)
    pins = checked(folder / "manifest.json", digest)
    return {k: checked(folder / (k + ".json"), pins[k]) for k in ("market", "books")}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pairs", type=int, choices=range(1, 31), default=10)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=False, parents=True)
    pins = {"market": write(args.folder / "market.json", market())}
    print("Complete market week:", pins, flush=True)
    records = books(args.pairs)
    pins["books"] = write(args.folder / "books.json", records)
    print("Manifest:", write(args.folder / "manifest.json", pins))
    print(summarize(records))
