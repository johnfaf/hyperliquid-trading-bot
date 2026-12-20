"""Offline, matched-signal execution replay. No connections to forward study state."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from math import floor, fsum
from pathlib import Path

from scripts.export_tradingview import PIN, millis
from scripts.pilot_costs import FEE, MAKER, SLIP_BPS, score, through
from scripts.run_portfolio_regime import history
from src.backtest.exit_protection import COSTS, STEP, settlements
from src.backtest.lower_turnover import utc

ARMS = ("taker", "post_skip", "post_cross", "post_both")
TAKE = float(FEE)
MAKE = float(MAKER)


def passive(tape, at, side, half, depth):
    # Only the last completed close is known at placement. Test the next candle.
    price = tape[at - STEP].close - side * half
    bar = tape[at]
    if side * (bar.open + side * half - price) <= 0:
        return price, "rejected"
    opposite = (bar.low if side == 1 else bar.high) + side * half
    return price, "filled" if through(price, opposite, side, depth) else "expired"


def cross(mid, side, half, slip):
    return (mid + side * half) * (1 + side * slip / 10000)


def signals(base):
    folder = base / "portfolio-investment/run-v1"
    raw = (folder / "evidence.json").read_bytes()
    payload = (folder / "joined.json").read_bytes()
    if sha256(raw).hexdigest() != PIN or sha256(payload).hexdigest() != json.loads(raw)["hashes"]["joined"]:
        raise ValueError("unverified archive")
    rows = json.loads(payload)["results"]["eth"]["billed"]["fills"]
    return [dict(symbol=r["symbol"], side=int(r["side"]), weight=r["weight"],
                 at=millis(r["signal"]) + 2 * STEP, end=millis(r["exit_time"]), reason=r["reason"])
            for r in rows if r["reason"] != "basis"]


def size(row, tape, pilot, *, budget=None, half_spread=None):
    half, scale = COSTS[row["symbol"]]
    if half_spread is not None:
        half = half_spread
    mid = tape[row["at"]].open
    cap = min(12, 100 * row["weight"]) if pilot else 10000 * row["weight"]
    if budget is not None:
        cap = min(cap, budget)
    qty = floor(scale * cap / ((mid + half) * 1.002)) / scale
    return qty if qty * (mid - half) * .998 >= 10 else 0


def trade(row, qty, tape, rates, pilot, arm, depth=1, slip=SLIP_BPS, *,
          stop_fraction=None, from_fill=False, hourly=False, half_spread=None):
    coin, side, at, end = (row[k] for k in ("symbol", "side", "at", "end"))
    half = COSTS[coin][0] if half_spread is None else half_spread
    start = at
    mid = tape[at].open
    quote = cross(mid, side, half, slip)
    entry, fee_in, posted = quote, TAKE, "none"
    if arm != "taker":
        limit, posted = passive(tape, at, side, half, depth)
        if abs(limit / mid - 1) > .002 or (pilot and not 10 <= qty * limit <= min(12, 100 * row["weight"])):
            posted = "rejected"
        if posted == "filled":
            entry, fee_in = limit, MAKE
        elif arm == "post_skip":
            return {"miss": posted}
        elif posted == "expired":
            start += STEP
            if start >= end:
                return {"miss": "exit_due"}
            entry = cross(tape[start].open, side, half, slip)
            if abs(entry / mid - 1) > .002 or (pilot and not 10 <= qty * entry <= min(12, 100 * row["weight"])):
                return {"miss": "chase_limit"}
    if not at <= start < end:
        raise ValueError("invalid decision sequence")
    # The pilot has an additional emergency stop. A same-bar breach counts against the order.
    distance = (.02 if pilot else 0.) if stop_fraction is None else stop_fraction
    if not 0 <= distance < 1:
        raise ValueError("invalid stop distance")
    anchor = entry if from_fill else (mid + side * half) * (1 + side * .002)
    stop = anchor * (1 - side * distance)
    reason = row["reason"]
    reference = tape[end].open
    if distance:
        for u in range(start, end + STEP, STEP):
            bar = tape[u]
            adverse = bar.open if u == end else (bar.low if side > 0 else bar.high)
            if side * (adverse - stop) <= 0:
                end, reason = u, "stop"
                reference = min(bar.open, stop) if side == 1 else max(bar.open, stop)
                break
    leave, fee_out = cross(reference, -side, half, slip), TAKE
    if arm == "post_both" and reason == "weekly":
        limit, status = passive(tape, end, -side, half, depth)
        if status == "filled":
            leave, fee_out = limit, MAKE
        elif status == "expired":
            end += STEP
            leave = cross(tape[end].open, -side, half, slip)
    fees = qty * (entry * fee_in + leave * fee_out)
    hour = 3600000
    dates = range((start // hour + 1) * hour, end + 1, hour) if hourly else settlements(coin, start, end)
    funding = qty * side * fsum(tape[u].open * rates[u] for u in dates)
    gross = qty * side * (leave - entry)
    before_cost = (side * (reference - mid) - funding / qty) / mid * 10000
    return dict(entry=entry, exit=leave, start=start, end=end, reason=reason, qty=qty, posted=posted,
                maker_exit=fee_out == MAKE, gross=gross, fees=fees, funding=funding,
                net=gross - fees - funding, before_cost_bps=before_cost)


def summarize(rows, arm):
    filled = [r[arm] for r in rows if "miss" not in r[arm]]
    return dict(signals=len(rows), filled=len(filled), maker_entries=sum(v["posted"] == "filled" for v in filled),
                maker_exits=sum(v["maker_exit"] for v in filled),
                wins=sum(v["net"] > 0 for v in filled),
                missed_taker_net=fsum(r["taker"]["net"] for r in rows if "miss" in r[arm]),
                **{k: fsum(v[k] for v in filled) for k in ("gross", "fees", "funding", "net")})


def replay(rows, prices, rates, pilot, depth=1, slip=SLIP_BPS):
    groups = defaultdict(list)
    for r in rows:
        groups[r["at"]].append(r)
    result, settled = [], []
    for at, group in sorted(groups.items()):
        if len(set(r["symbol"] for r in group)) != len(group) or sum(r["weight"] for r in group) > 1.000001:
            raise ValueError("duplicate or overallocated week")
        for row in sorted(group, key=lambda r: (-r["weight"], r["symbol"])):
            coin = row["symbol"]
            tape = prices[coin]
            qty = size(row, tape, pilot)
            if not qty:
                continue
            gate = score([value for t, value in settled if t < at], 20000 * COSTS[coin][0] / tape[at].open)
            outcomes = {arm: trade(row, qty, tape, rates[coin], pilot, arm, depth, slip) for arm in ARMS}
            base = outcomes["taker"]
            settled.append((base["end"], base["before_cost_bps"]))
            result.append(dict(time=utc(at), coin=coin, side=row["side"], gate=gate, **outcomes))
            if pilot:
                break
    return result


def summary(rows):
    return {arm: summarize(rows, arm) for arm in ARMS}


def run(base, out):
    signals_ = signals(base)
    prices, rates, _ = history(base)
    report = dict(archive=PIN, signals=len(signals_), maker=MAKE, taker=TAKE)
    for pilot, name in ((False, "shared"), (True, "pilot")):
        rows = replay(signals_, prices, rates, pilot)
        report[name] = dict(first=rows[0]["time"], last=rows[-1]["time"],
                            all=summary(rows), year_2026=summary([r for r in rows if r["time"].startswith("2026")]),
                            gated=summary([r for r in rows if r["gate"]["eligible"]]),
                            symbols={coin: summary([r for r in rows if r["coin"] == coin]) for coin in COSTS},
                            sensitivity={f"depth_{depth}_slip_{slip}": summary(replay(signals_, prices, rates, pilot, depth, slip))
                                         for depth, slip in ((1, 1), (3, 4), (5, 4))})
        for arm in ("post_skip", "post_cross"):
            # Same entries and exits, changing the entry fee alone, not the fill price.
            report[name][arm + "_pure_fee_saving"] = fsum(
                r[arm]["entry"] * r[arm]["qty"] * (TAKE - MAKE)
                for r in rows if r[arm].get("posted") == "filled")
        (out / (name + "-trades.json")).write_text(json.dumps(rows, allow_nan=False, indent=2))
    (out / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    print(json.dumps({name: report[name]["all"] for name in ("shared", "pilot")}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.evidence, args.out)
