"""Matched stop and execution experiments. No order or trading-service interface."""
from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import fsum, isfinite, log, sqrt
from pathlib import Path
from statistics import stdev

import numpy as np

from scripts.pilot_costs import SLIP_BPS
from scripts.replay_pilot_execution import MAKE, PIN, TAKE, signals, size, trade
from scripts.run_portfolio_regime import history
from src.backtest.exit_protection import COSTS, DAY, STEP, settlements
from src.backtest.lower_turnover import utc

STOPS = {"model": 0., "one": .01, "two": .02, "fill_two": .02, "three": .03,
         "four": .04, "six": .06, "vol": None}
ROUTES = ("taker", "maker_first", "asset", "adaptive", "hybrid")
HOUR = DAY // 24


def features(closes, sigma, side, spread_bps):
    """All 289 levels precede placement. Urgency must exceed the cost of crossing."""
    if (len(closes) != 289 or side not in (-1, 1) or not isfinite(sigma) or sigma <= 0
            or not 0 < spread_bps <= 20 or not all(isfinite(v) and v > 0 for v in closes)):
        raise ValueError("invalid route inputs")
    changes = [10000 * log(b / a) for a, b in zip(closes, closes[1:])]
    fast, slow = stdev(changes[-12:]), stdev(changes)
    momentum = side * fsum(changes[-3:])
    hurdle = spread_bps + SLIP_BPS + (TAKE - MAKE) * 10000
    urgent = momentum > hurdle and (momentum > fast * sqrt(3) / 2 or fast > 1.5 * slow)
    return dict(sigma=sigma, stop=max(.02, min(.06, sigma)), momentum=momentum,
                spread_bps=spread_bps, fast=fast, slow=slow, hurdle=hurdle, urgent=urgent)


def choice(coin, policy, state):
    if policy not in ROUTES or coin not in COSTS:
        raise ValueError("unregistered route")
    if policy == "taker" or (policy in ("asset", "hybrid") and coin == "ETH"):
        return "taker"
    if policy in ("adaptive", "hybrid") and state["urgent"]:
        return "taker"
    return "post_cross"


def prior(row, tape):
    at = row["at"]
    w = at - 2 * STEP
    prices = [tape[w - n * DAY - STEP].close for n in range(30, -1, -1)]
    moves = [log(b / a) for a, b in zip(prices, prices[1:])]
    sigma = max(stdev(moves), stdev(moves[-7:]))
    closes = [tape[at - n * STEP].close for n in range(289, 0, -1)]
    return features(closes, sigma, row["side"], 20000 * COSTS[row["symbol"]][0] / tape[at].open)


def charges(coin, start, end, hourly):
    if hourly:
        return range((start // HOUR + 1) * HOUR, end + 1, HOUR)
    return settlements(coin, start, end)


def mark_leg(row, fill, tape, rates, half, slip, hourly):
    """Dollar P&L on liquidation for each held bar, aligned to the common entry grid."""
    start, end, side, qty = fill["start"], fill["end"], row["side"], fill["qty"]
    if not row["at"] <= start <= end <= row["end"] or (end-start) % STEP:
        raise ValueError("invalid holding interval")
    offset = (start - row["at"]) // STEP
    bars = [tape[t] for t in range(start, end, STEP)]
    # On an intrabar trigger a favorable extreme might precede a stop. Never use
    # later adverse prices once closed, or post-exit highs on a gap through the stop.
    intra = False
    if fill["reason"] == "stop" and end < row["end"]:
        opened = tape[end].open
        trigger_or_gap = fill["exit"] / (1 - side * slip / 10000) + side * half
        intra = side * (opened - trigger_or_gap) > 1e-9
        if intra:
            bars.append(tape[end])
    paid = np.zeros(len(bars) + 1)
    for t in charges(row["symbol"], start, end, hourly):
        paid[(t - start) // STEP] = side * qty * tape[t].open * rates[t]
    if abs(fsum(paid) - fill["funding"]) > 1e-7:
        raise ValueError("funding did not reconcile")
    entry_rate = MAKE if fill["posted"] == "filled" else TAKE
    slope = qty * (side - TAKE) * (1 - side * slip / 10000)
    const = -qty * (side + entry_rate) * fill["entry"] - slope * side * half - paid.cumsum()[:-1]
    highs = np.array([b.high for b in bars])
    lows = np.array([b.low for b in bars])
    good, bad = (highs, lows) if side > 0 else (lows, highs)
    upper, lower = const + slope * good, const + slope * bad
    if intra:
        lower[-1] = fill["net"]
        upper[-1] = max(upper[-1], lower[-1])
    return offset, upper, lower


def weekly_path(legs):
    length = max((i + len(hi) for _, (i, hi, lo) in legs), default=0) + 1
    high, low = np.zeros(length), np.zeros(length)
    for fill, (i, up, down) in legs:
        cut = i + len(up)
        high[i:cut] += up
        low[i:cut] += down
        high[cut:] += fill["net"]
        low[cut:] += fill["net"]
    if not (np.all(np.isfinite(high)) and np.all(high >= low) and high[-1] == low[-1]):
        raise ValueError("invalid mark path")
    return high, low


def week(rows, prices, rates, pilot, depth=1, slip=SLIP_BPS, hourly=False, balances=None):
    """Freeze eligibility, sizing and routing once before simulating any arm."""
    if (len({r["symbol"] for r in rows}) != len(rows) or len({r["at"] for r in rows}) != 1
            or fsum(r["weight"] for r in rows) > 1.000001 or any(not 0 < r["weight"] <= 1 for r in rows)):
        raise ValueError("invalid weekly allocations")
    eligible = []
    for r in sorted(rows, key=lambda v: (-v["weight"], v["symbol"])):
        coin = r["symbol"]
        tape = prices[coin]
        qty = size(r, tape, pilot, half_spread=r["half"] if hourly else None)
        if qty:
            state = r["frozen"] if hourly else prior(r, tape)
            eligible.append((r, qty, state))
            if pilot:
                break
    cache, results = {}, {}
    weight = fsum(r["weight"] for r, _, _ in eligible)
    for name, pct in STOPS.items():
        for policy in ROUTES:
            orders, legs = [], []
            arm = name + ":" + policy
            cash = (balances or {}).get(arm, {}).get("cash", 100 if pilot else 10000)
            if not isfinite(cash) or cash <= 0:
                raise ValueError("invalid starting balance")
            for r, nominal, state in eligible:
                coin = r["symbol"]
                half = r["half"] if hourly else COSTS[coin][0]
                # Reserve fees before seeing which passive legs will fill. No recycling
                # a skipped entry into another symbol, and no leverage after a loss.
                qty = nominal
                if cash < (12 if pilot else 10000 * weight):
                    budget = cash * (1 - TAKE) * r["weight"] / weight
                    qty = size(r, prices[coin], pilot, budget=budget, half_spread=half)
                    if not qty:
                        continue
                route = choice(coin, policy, state)
                distance = state["stop"] if pct is None else pct
                key = coin, name, route, qty
                if key not in cache:
                    fill = trade(r, qty, prices[coin], rates[coin], pilot, route, depth, slip,
                                 stop_fraction=distance, from_fill=name == "fill_two",
                                 hourly=hourly, half_spread=half)
                    marks = None if "miss" in fill else mark_leg(
                        r, fill, prices[coin], rates[coin], half, slip, hourly)
                    cache[key] = (fill, marks)
                fill, marks = cache[key]
                if marks is not None:
                    legs.append((fill, marks))
                orders.append(dict(coin=coin, side=r["side"], route=route, distance=distance, **fill))
            results[arm] = (orders, weekly_path(legs))
    return results


def initial(capital):
    return dict(capital=capital, cash=capital, peak=capital, max_dd=0., dd_at=None, gross=0., fees=0.,
                funding=0., fills=0, stopped=0, wins=0, missed=0, posts=0, makers=0)


def account(book, at, orders, path):
    high, low = path
    equity = book["cash"]
    peaks = np.maximum.accumulate(np.maximum(book["peak"], equity + high))
    loss = 100 * (1 - (equity + low) / peaks)
    if (equity + low).min() <= 0:
        raise ValueError("account depleted")
    worst = int(loss.argmax())
    if loss[worst] > book["max_dd"]:
        book.update(max_dd=float(loss[worst]), dd_at=utc(at + worst * STEP))
    book["peak"] = float(peaks[-1])
    fills = [r for r in orders if "miss" not in r]
    booked = fsum(r["entry"] * r["qty"] * (1 + TAKE) for r in fills)
    if booked > equity + 1e-6:
        raise ValueError("unfunded orders")
    book["posts"] += sum(r["route"] == "post_cross" for r in orders)
    book["makers"] += sum(r["posted"] == "filled" for r in fills)
    book["missed"] += len(orders) - len(fills)
    book["fills"] += len(fills)
    book["stopped"] += sum(r["reason"] == "stop" for r in fills)
    book["wins"] += sum(r["net"] > 0 for r in fills)
    for k in ("gross", "fees", "funding"):
        book[k] += fsum(r[k] for r in fills)
    book["net"] = book["gross"] - book["fees"] - book["funding"]
    book["cash"] = book["capital"] + book["net"]
    if abs(equity + low[-1] - book["cash"]) > 1e-6:
        raise ValueError("balance did not reconcile")


def replay(rows, prices, rates, pilot, depth=1, slip=SLIP_BPS):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["at"]].append(row)
    periods = {"all": {}, "earlier": {}, "2026": {}}
    log_rows = []
    capital = 100 if pilot else 10000
    previous = -1
    for at, group in sorted(grouped.items()):
        if at <= previous:
            raise ValueError("overlapping weekly groups")
        previous = max(r["end"] for r in group)
        sample = "2026" if datetime.fromtimestamp(at/1000, timezone.utc).year == 2026 else "earlier"
        result = week(group, prices, rates, pilot, depth, slip, balances=periods["all"])
        split = result if sample == "earlier" else week(
            group, prices, rates, pilot, depth, slip, balances=periods[sample])
        for key, (orders, path) in result.items():
            account(periods["all"].setdefault(key, initial(capital)), at, orders, path)
            account(periods[sample].setdefault(key, initial(capital)), at, *split[key])
            log_rows.append(dict(at=at, arm=key, orders=orders))
    return periods, log_rows


def diagnostics(records):
    cases = defaultdict(dict)
    for row in records:
        stop, route = row["arm"].split(":")
        if route == "taker" and stop in ("two", "model"):
            for order in row["orders"]:
                cases[row["at"], order["coin"]][stop] = order
    hit = [r for r in cases.values() if r["two"]["reason"] == "stop"]
    return dict(hits=len(hit), later_profitable=sum(r["model"]["net"] > 0 for r in hit),
                helped=sum(r["two"]["net"] > r["model"]["net"] for r in hit),
                saved=fsum(max(0., r["two"]["net"] - r["model"]["net"]) for r in hit),
                forfeited=fsum(max(0., r["model"]["net"] - r["two"]["net"]) for r in hit))


def run(base, out):
    rows = signals(base)
    prices, rates, _ = history(base)
    study = dict(archive=PIN, first=utc(min(r["at"] for r in rows)), last=utc(max(r["at"] for r in rows)),
                 stops=STOPS, routes=ROUTES, orders_enabled=False)
    for name, pilot in (("pilot", True), ("shared", False)):
        primary, records = replay(rows, prices, rates, pilot)
        trace = json.dumps(records, allow_nan=False, separators=(",", ":")).encode()
        (out / (name + "-trades.json")).write_bytes(trace)
        study[name] = dict(**primary, stop_effect=diagnostics(records), trace_sha256=sha256(trace).hexdigest())
        for label, depth, slip in (("strict", 5, 4), ("low_slip", 1, 1)):
            check, _ = replay(rows, prices, rates, pilot, depth, slip)
            study[name][label] = check["all"]
        print(name, study[name]["stop_effect"], flush=True)
    (out / "summary.json").write_text(json.dumps(study, allow_nan=False, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.evidence, args.out)
