"""Offline shared cash SMA24 crossover replay. No account or broker interface."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import floor, fsum
from pathlib import Path

from scripts.replay_pilot_execution import MAKE, passive
from scripts.run_paper_pilot import HOUR, LOOKBACK, MAX_NOTIONAL, SPEC, STOP, TAKE_PROFIT
from scripts.run_portfolio_regime import history
from src.backtest.exit_protection import COSTS, STEP, settlements
from src.backtest.lower_turnover import utc
from src.trading.paper_watch import technicals

CAPITAL = 10000.
START = int(datetime(2022, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
YEAR = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
END = int(datetime(2026, 12, 1, tzinfo=timezone.utc).timestamp() * 1000)
FEE = SPEC["taker_fee_bps"] / 10000
SLIP = SPEC["slippage_bps_each_way"] / 10000
CHASE = .002
ARMS = {"fixed": MAX_NOTIONAL, "scaled": CAPITAL * MAX_NOTIONAL / SPEC["starting_cash"],
        "volatility": CAPITAL * MAX_NOTIONAL / SPEC["starting_cash"], "thirds": CAPITAL / 3}


def opportunities(prices, start, end):
    result = defaultdict(list)
    for coin, tape in sorted(prices.items()):
        for hour in range(start, end, HOUR):
            # The last close here is the 5m bar ending exactly at the boundary.
            closes = [tape[hour - i * HOUR - STEP].close for i in range(LOOKBACK, -1, -1)]
            if closes[-2] <= fsum(closes[:-1]) / LOOKBACK and closes[-1] > fsum(closes[1:]) / LOOKBACK:
                prior = [tape[hour - i * HOUR - STEP].close for i in range(48, -1, -1)]
                result[hour].append((coin, technicals(prior, hour)["factor"]))
    return result


def trigger(position, bar, at):
    stop, target = position["stop"], position["target"]
    side = position.get("side", 1)
    if side * (bar.open - stop) <= 0:
        return bar.open, "stop_gap"
    if side * (bar.open - target) >= 0:
        return bar.open, "target_gap"
    if at >= position["at"] + 24 * HOUR:
        return bar.open, "time"
    bad, good = (bar.low, bar.high) if side == 1 else (bar.high, bar.low)
    hit = side * (good - target) >= 0
    if side * (bad - stop) <= 0:
        return stop, "both_stop_first" if hit else "stop"
    if hit:
        return target, "target"
    return None, None


def fees(p, exit_price):
    if p.get("posted") == "filled":
        return p["qty"] * (exit_price * FEE + p["price"] * MAKE)
    return p["qty"] * (exit_price + p["price"]) * FEE


def net(p, exit_price):
    return (p.get("side", 1) * p["qty"] * (exit_price - p["price"]) -
            fees(p, exit_price) - p["funding"])


def simulate(prices, rates, signals, start, end, arm, slip=SLIP, *, hourly=False, maker_depth=None,
             maker_policy=None):
    """A negative signal factor denotes a short. Reserve full notional on both sides."""
    cash = peak = CAPITAL
    max_dd = high_used = 0.
    positions, trades = {}, []
    pending, attempts = {}, Counter()
    if maker_depth is not None and not 0 < maker_depth <= 10:
        raise ValueError("invalid post depth")
    missed = 0
    dd_at = None

    def liquidate(c, raw):
        side = positions[c].get("side", 1)
        return (raw - side * COSTS[c][0]) * (1 - side * slip)

    def close(c, at, price, reason):
        nonlocal cash
        value = liquidate(c, price)
        p = positions.pop(c)
        pnl = net(p, value)
        trades.append(dict(**p, coin=c, exit=value, end=at, reason=reason, net=pnl,
                           fees=fees(p, value),
                           gross=p.get("side", 1) * p["qty"] * (value - p["price"])))
        cash += pnl

    for t in range(start, end, STEP):
        if not positions and not pending and t not in signals:
            continue
        # Pay funding on carried inventory, then process observable opening gaps
        # and expiries. Never recycle a later intrabar exit into the opening auction.
        for c, p in list(positions.items()):
            bar = prices[c][t]
            side = p.get("side", 1)
            if t % HOUR == 0 and (hourly or t in settlements(c, t - STEP, t)):
                p["funding"] += side * p["qty"] * bar.open * rates[c][t]
            if (side * (bar.open - p["stop"]) <= 0 or side * (bar.open - p["target"]) >= 0
                    or t >= p["at"] + 24 * HOUR):
                raw, why = trigger(p, bar, t)
                close(c, t, raw, why)

        if pending or t in signals:
            batch = signals.get(t, [])
            if (len({c for c, _ in batch}) != len(batch)
                    or any(not 0 < abs(f) <= 1 for _, f in batch)):
                raise ValueError("duplicate or invalid signal")
            requested = [(c, f) for c, f in batch if c not in positions and c not in pending]
            used = fsum(p["qty"] * p["price"] * (1 + FEE) for p in positions.values())
            equity = cash + fsum(net(p, liquidate(c, prices[c][t].open)) for c, p in positions.items())
            available = max(0., min(equity, cash, CAPITAL) - used)
            # Reserve before testing any fill. Never redistribute missed orders within a batch.
            if arm == "adaptive":
                available = max(0., min(available, .44 * equity - used))
            elif arm == "risk_target":
                # At most two full sleeves. Scale down new risk, never force a sale.
                available = max(0., min(available, 2 * equity / 3 - used))
            reserved = fsum(order[1] for order in pending.values())
            free = available / (1 + FEE)
            shrink = min(1., free / reserved) if reserved else 1.
            work = [(c, side, amount * shrink, orig, mid)
                    for c, (side, amount, orig, mid) in pending.items()]
            pending = {}
            share = max(0., free - reserved) / max(1, len(requested))
            for c, f in requested:
                if arm == "adaptive":
                    throttle = max(.25, min(1., 1 - (1 - equity / peak - .04) * 18.75))
                    allocation = min(share, ARMS["thirds"] * abs(f) * throttle)
                elif arm == "risk_target":
                    # Only the previous peak and currently observable opening marks.
                    dd = 1 - equity / peak
                    throttle = max(.25, min(1., 1 - (dd - .03) * .75 / .04))
                    allocation = min(share, ARMS["thirds"] * abs(f) * throttle)
                elif arm == "dynamic":
                    dd = 1 - equity / peak
                    throttle = max(.30, min(1., 1 - (dd - .03) * .70 / .05))
                    allocation = min(share, ARMS["thirds"] * abs(f) * throttle)
                else:
                    allocation = min(ARMS[arm], share) * (abs(f) if arm == "volatility" else 1.)
                work.append((c, 1 if f > 0 else -1, allocation, t, None))
            for c, side, allocation, orig, mid in work:
                half, scale = COSTS[c]
                entry = (prices[c][t].open + side * half) * (1 + side * slip)
                if maker_depth is not None:
                    posted = "expired"
                    if mid is None:
                        mid = prices[c][t - STEP].close
                        if maker_policy is None:
                            limit, posted = passive(prices[c], t, side, half, maker_depth)
                        else:
                            limit, posted = maker_policy(c, t, side, allocation, maker_depth)
                            if posted not in ("filled", "expired", "rejected"):
                                attempts[posted] += 1
                                missed += 1
                                continue
                        attempts[posted] += 1
                        if posted == "expired":
                            if t + STEP < end:
                                pending[c] = (side, allocation, t, mid)
                            else:
                                missed += 1
                            continue
                        if posted == "filled":
                            entry = limit
                    if posted != "filled" and abs(entry / mid - 1) > CHASE:
                        missed += 1
                        attempts["chase_skip"] += 1
                        continue
                qty = floor(scale * allocation / entry) / scale
                if qty * entry < 10:
                    missed += 1
                    continue
                positions[c] = dict(price=entry, at=t, qty=qty, funding=0.,
                                    stop=entry * (1 - side * STOP), target=entry * (1 + side * TAKE_PROFIT))
                if side < 0:
                    positions[c]["side"] = side
                if maker_depth is not None:
                    positions[c].update(posted=posted, signal_at=orig)
                used += qty * entry * (1 + FEE)
            if used > min(CAPITAL, cash) + 1e-5 and (requested or work):
                raise ValueError("unfunded entry")
            high_used = max(high_used, used)

        upper = lower = cash
        for c, p in list(positions.items()):
            bar = prices[c][t]
            raw, why = trigger(p, bar, t)
            if p.get("posted") == "filled" and p["at"] == t:
                # OHLC cannot establish a favorable excursion *after* the fill.
                # Charge any adverse breach, never bank a fill-bar target.
                side = p.get("side", 1)
                breached = bar.low <= p["stop"] if side > 0 else bar.high >= p["stop"]
                raw, why = (p["stop"], "stop") if breached else (None, None)
            if p.get("side", 1) > 0:
                good, bad = min(bar.high, p["target"]), max(bar.low, p["stop"])
            else:
                good, bad = max(bar.low, p["target"]), min(bar.high, p["stop"])
            upper += net(p, liquidate(c, good))
            lower += net(p, liquidate(c, bad))
            if raw is not None:
                close(c, t, raw, why)
            elif t + STEP == end:
                close(c, t + STEP, bar.close, "window_end")
        peak = max(peak, upper, cash if not positions else 0.)
        drawdown = 100 * (1 - lower / peak)
        if drawdown > max_dd:
            max_dd, dd_at = drawdown, utc(t)
        if lower <= 0:
            raise ValueError("capital depleted")
    if positions or pending or abs(cash - CAPITAL - fsum(x["net"] for x in trades)) > 1e-5:
        raise ValueError("unreconciled portfolio")
    by_coin = {}
    for c in prices:
        legs = [x for x in trades if x["coin"] == c]
        by_coin[c] = dict(n=len(legs), net=fsum(x["net"] for x in legs), wins=sum(x["net"] > 0 for x in legs))
    summary = dict(net=cash - CAPITAL, cash=cash, dd=max_dd, dd_at=dd_at, high_used=high_used,
                   trades=len(trades), wins=sum(r["net"] > 0 for r in trades), coins=by_coin,
                   both=sum(r["reason"] == "both_stop_first" for r in trades), skipped=missed,
                   **{k: fsum(r[k] for r in trades) for k in ("gross", "fees", "funding")})
    if maker_depth is not None:
        makers = [x for x in trades if x["posted"] == "filled"]
        summary.update(attempts=dict(attempts), maker_fills=len(makers),
                       fee_credit=fsum(x["qty"] * x["price"] * (FEE - MAKE) for x in makers))
    if abs(summary["gross"] - summary["fees"] - summary["funding"] - summary["net"]) > 1e-5:
        raise ValueError("costs did not reconcile")
    return summary, trades


def run(base, out):
    prices, rates, _ = history(base)
    for c in COSTS:
        if any(t not in prices[c] for t in range(START - 49 * HOUR, END, STEP)):
            raise ValueError("missing candles")
        if any(t not in rates[c] for t in settlements(c, START, END - STEP)):
            raise ValueError("missing funding")
    signals = opportunities(prices, START, END)
    report = dict(capital=CAPITAL, start=utc(START), end_exclusive=utc(END), fee=FEE,
                  slippage=SLIP, budgets=ARMS, orders_enabled=False)
    for label, start, slip in (("all", START, SLIP), ("2026", YEAR, SLIP), ("stress", START, 2 * SLIP)):
        report[label] = {}
        for arm in ARMS:
            row, trace = simulate(prices, rates, signals, start, END, arm, slip)
            if label == "all":
                raw = json.dumps(trace, allow_nan=False, separators=(",", ":")).encode()
                (out / (arm + ".json")).write_bytes(raw)
                row["trace_sha256"] = sha256(raw).hexdigest()
            report[label][arm] = row
            print(label, arm, row["trades"], round(row["net"], 2), round(row["dd"], 2), flush=True)
    (out / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.evidence, args.out)
