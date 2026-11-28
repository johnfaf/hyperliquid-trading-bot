"""A frozen five-day channel breakout, with paired controls and no order interface."""

from collections import Counter, defaultdict
from math import fsum, log
from random import Random
from statistics import mean

DAY = 86_400_000
HOUR = DAY // 24
BAR = 4 * HOUR
PROTOCOL = "slow_channel_trend_btc_eth_v1"
CHANNEL = 30
TREND = 180
SLOPE = 60
HOLD = 12
SLEEVE = 75.0
CASES = {"gross": (0.0, 0.0), "base": (5.0, 4.5), "stress": (12.0, 4.5)}


def features(bars):
    """Every item is available at the close of its own bar."""
    result = []
    trend = []
    for i, bar in enumerate(bars):
        close = bar.close
        trend.append(
            mean(item.close for item in bars[i - TREND + 1 : i + 1])
            if i >= TREND - 1
            else None
        )
        if i < TREND + SLOPE - 1:
            result.append((0, 0, None))
            continue
        direction = (
            1
            if close > trend[i] > trend[i - SLOPE]
            else -1
            if close < trend[i] < trend[i - SLOPE]
            else 0
        )
        prior = bars[i - CHANNEL : i]
        signal = (
            1
            if direction == 1 and close > max(b.high for b in prior)
            else -1
            if direction == -1 and close < min(b.low for b in prior)
            else 0
        )
        vol = mean((b.high - b.low) / b.close for b in bars[i - HOLD : i])
        result.append((signal, direction, vol))
    return result


def priced(bars, entry, exit_, side, funding, case):
    bps, fee_bps = CASES[case]
    slip, fee = bps / 10_000, fee_bps / 10_000
    entering, leaving = bars[entry], bars[exit_]
    bought = entering.open * (1 + side * slip)
    sold = leaving.open * (1 - side * slip)
    qty = SLEEVE / (bought * (1 + fee))
    gross = qty * side * (sold - bought)
    fees = qty * (bought + sold) * fee
    carry = 0.0
    if case != "gross":

        def charges():
            for stamp in range(entering.t, leaving.t, HOUR):
                observed, rate = funding[stamp]
                if not stamp <= observed < stamp + HOUR:
                    raise ValueError("invalid funding timestamp")
                mark = bars[entry + (stamp - entering.t) // BAR].open
                # The four-hour open approximates the unobserved hourly funding mark.
                yield side * rate * qty * mark

        carry = fsum(charges())
    return {
        "gross_price_pnl": gross,
        "fees": fees,
        "funding": carry,
        "net": gross - fees - carry,
    }


def opportunities(bars, points, start, end):
    """Choose signals and earlier matched windows without accessing return labels."""
    rows = []
    occupied = set()
    used_controls = set()
    counts = Counter()
    for i, (side, _, vol) in enumerate(points):
        decided = bars[i].t + BAR
        if not start <= decided < end or not side:
            continue
        counts["signals"] += 1
        entry = i + 1
        exit_ = entry + HOLD
        if decided + HOLD * BAR >= end:
            counts["crosses_boundary"] += 1
            continue
        if entry in occupied:
            counts["overlapping"] += 1
            continue
        occupied.update(range(entry, exit_ + 1))
        viable = []
        # Same UTC four-hour slot, same trend backdrop and comparable trailing ranges.
        for j in range(max(0, i - 180), i - HOLD - 1):
            signal, regime, control_vol = points[j]
            begin = j + 1
            stop = begin + HOLD
            if (
                signal
                or regime != side
                or not vol
                or not control_vol
                or bars[begin].t < start
                or bars[begin].t % DAY != decided % DAY
                or not 2 / 3 <= control_vol / vol <= 1.5
            ):
                continue
            if any(k in occupied or k in used_controls for k in range(begin, stop + 1)):
                continue
            viable.append((abs(log(control_vol / vol)), -begin, begin))
        control = min(viable)[2] if viable else None
        if control is not None:
            used_controls.update(range(control, control + HOLD + 1))
        counts["matched" if control is not None else "unmatched"] += 1
        rows.append(
            {
                "entry": entry,
                "exit": exit_,
                "control": control,
                "side": side,
                "decision_ms": decided,
                "prior_range_fraction": vol,
            }
        )
    return rows, dict(counts)


def weekly_band(rows, start, finish, value):
    totals = defaultdict(float)
    for row in rows:
        totals[(row["decision_ms"] - start) // (7 * DAY)] += value(row)
    if len(totals) < 8:
        return None
    weeks = [totals[i] for i in range((finish - start + 7 * DAY - 1) // (7 * DAY))]
    rng = Random(20261128)
    samples = []
    for _ in range(2000):
        draw = []
        while len(draw) < len(weeks):
            i = rng.randrange(len(weeks) - 1)
            draw.extend(weeks[i : i + 2])
        samples.append(fsum(draw[: len(weeks)]))
    samples.sort()
    return [samples[49], samples[1949]]


def stats(rows, case):
    nets = [row["results"][case]["net"] for row in rows]
    wins = [value for value in nets if value > 0]
    losses = [value for value in nets if value < 0]
    balance = peak = drawdown = 0.0
    for value in nets:
        balance += value
        peak = max(peak, balance)
        drawdown = max(drawdown, peak - balance)
    return {
        "closed": len(nets),
        "wins": len(wins),
        "net": fsum(nets),
        "win_rate": len(wins) / len(nets) if nets else None,
        "avg_win": fsum(wins) / len(wins) if wins else None,
        "avg_loss": fsum(losses) / len(losses) if losses else None,
        "profit_factor": fsum(wins) / -fsum(losses) if losses else None,
        "without_best": fsum(nets) - max([0.0, *nets]),
        "realized_drawdown": drawdown,
        "fees": fsum(row["results"][case]["fees"] for row in rows),
        "funding": fsum(row["results"][case]["funding"] for row in rows),
    }


def study(bars, funding, start, end):
    points = features(bars)
    rows, coverage = opportunities(bars, points, start, end)
    for row in rows:
        row["results"] = {
            case: priced(bars, row["entry"], row["exit"], row["side"], funding, case)
            for case in CASES
        }
        row["entry_ms"] = bars[row["entry"]].t
        row["exit_ms"] = bars[row["exit"]].t
        control = row["control"]
        if control is not None:
            row["control_ms"] = bars[control].t
            row["controls"] = {
                case: priced(bars, control, control + HOLD, row["side"], funding, case)
                for case in CASES
            }
    matched = [row for row in rows if "controls" in row]
    report = {}
    begin = next(i for i, b in enumerate(bars) if b.t == start)
    final = next(i for i, b in enumerate(bars) if b.t == end - BAR)
    for case in CASES:

        def lift(row):
            return row["results"][case]["net"] - row["controls"][case]["net"]

        quarterly = [
            fsum(
                row["results"][case]["net"]
                for row in rows
                if min(3, (row["decision_ms"] - start) // (91 * DAY)) == quarter
            )
            for quarter in range(4)
        ]
        report[case] = {
            **stats(rows, case),
            "long": stats([r for r in rows if r["side"] == 1], case),
            "short": stats([r for r in rows if r["side"] == -1], case),
            "passive": priced(bars, begin, final, 1, funding, case)["net"],
            "quarterly": quarterly,
            "pairs": len(matched),
            "paired_lift": fsum(lift(row) for row in matched),
            "paired_lift_band": weekly_band(matched, start, end, lift),
            "net_band": weekly_band(
                rows, start, end, lambda row: row["results"][case]["net"]
            ),
        }
    return {"coverage": coverage, "results": report}, rows


def decision(dev, primary, secondary):
    dev, btc, eth = (r["results"]["stress"] for r in (dev, primary, secondary))
    checks = {
        "positive_calibration": dev["net"] > 0,
        "adequate_btc_sample": btc["closed"] >= 30 and btc["pairs"] >= 20,
        "btc_beats_cash_and_passive_without_best_trade": btc["without_best"]
        > max(0.0, btc["passive"]),
        "btc_positive_in_three_quarters": sum(x > 0 for x in btc["quarterly"]) >= 3,
        "btc_net_and_matched_lift_bands_above_zero": all(
            band is not None and band[0] > 0.0
            for band in (btc["net_band"], btc["paired_lift_band"])
        ),
        "eth_consistency": eth["closed"] >= 20 and eth["without_best"] > 0.0,
    }
    return {
        "checks": checks,
        "state": "candidate_for_quote_shadow"
        if all(checks.values())
        else "not_qualified",
        "paper_approval": False,
        "live_approval": False,
    }
