"""Paired candle screening for one fixed signal; no order or account interface."""

from collections import Counter, defaultdict
from random import Random
from statistics import fmean

from src.backtest.candle_exit_replay import BAR_MS, HOUR_MS, TAKER_FEE

PROTOCOL = "btc_entry_timing_lab_v1"
POLICIES = ("immediate", "wait_one", "retracement", "skip")
COSTS = {"base": 5, "stress": 12}
HOLD = 16
LIMIT_BARS = 2
RETRACE_ATR = 0.25
SLEEVE = 75.0
DAY_MS = 24 * HOUR_MS
WEEK_MS = 7 * DAY_MS


def replay(bars, decisions, volume_ratios, funding, start, end):
    """Lock a common sleeve from decision to scheduled exit for fair pairing."""
    rows = []
    occupied_until = -1
    for i, (bar, decision, ratio) in enumerate(
        zip(bars, decisions, volume_ratios, strict=True)
    ):
        decided = bar.t + BAR_MS
        if not start <= decided < end or not decision.side:
            continue
        anchor = i + 1
        out = anchor + HOLD
        exit_at = decided + HOLD * BAR_MS
        side = decision.side
        atr = decision.atr_pct * bars[i - 1].close
        row = {
            "opportunity_id": f"BTC:{decided}",
            "signal_at_ms": decided,
            "input_available_as_of_ms": decided,
            "observed_arrival_ms": None,
            "feature_basis": "completed_candle",
            "side": side,
            "signal_close": bar.close,
            "prior_atr": atr,
            "volume_ratio": ratio,
            "regime": decision.regime,
            "scheduled_exit_ms": exit_at,
        }
        rows.append(row)
        if exit_at >= end:
            row["state"] = "fold_boundary"
            continue
        if decided <= occupied_until:
            row["state"] = "shared_sleeve_reserved"
            continue
        if out >= len(bars) or bars[out].t != exit_at:
            raise ValueError("missing common exit bar")
        occupied_until = exit_at
        row["state"] = "paired"
        row["outcomes"] = {
            case: {
                policy: outcome(
                    bars, anchor, out, side, bar.close, atr, funding, policy, cost
                )
                for policy in POLICIES
            }
            for case, cost in COSTS.items()
        }
    return rows


def outcome(bars, anchor, out, side, close, atr, funding, policy, cost_bps):
    if policy == "skip":
        return {"state": "skipped", "pnl": 0.0}
    slip = cost_bps / 10_000
    limit = None
    if policy == "retracement":
        limit = close - side * RETRACE_ATR * atr
        if limit <= 0:
            raise ValueError("invalid limit price")
        threshold = limit * (1 - side * slip)
        entry = next(
            (
                k
                for k in range(anchor, anchor + LIMIT_BARS)
                if (bars[k].low < threshold if side > 0 else bars[k].high > threshold)
            ),
            None,
        )
        if entry is None:
            return {"state": "expired_unfilled", "pnl": 0.0, "limit": limit}
        # Do not give an assumed queue position, favorable opening gap or maker rebate.
        bought = limit
    else:
        entry = anchor + (policy == "wait_one")
        bought = bars[entry].open * (1 + side * slip)
    sold = bars[out].open * (1 - side * slip)
    qty = SLEEVE / (bought * (1 + TAKER_FEE))
    paid = (bought + sold) * qty * TAKER_FEE
    funding_cost = 0.0
    for k in range(entry, out):
        bar = bars[k]
        if bar.t % HOUR_MS:
            continue
        observed, rate = funding[bar.t]
        if not bar.t <= observed < bar.t + BAR_MS:
            raise ValueError("funding event outside its settlement bar")
        charge = side * rate * qty * bar.open
        # Fill time inside a limit candle is unknown; do not credit an ambiguous rebate.
        funding_cost += max(charge, 0.0) if limit is not None and k == entry else charge
    gross = side * (sold - bought) * qty
    return {
        "state": "modeled_fill",
        "entry_bar_ms": bars[entry].t,
        "entry_price": bought,
        "limit": limit,
        "exit_price": sold,
        "fees": paid,
        "funding": funding_cost,
        "gross_pnl": gross,
        "pnl": gross - paid - funding_cost,
    }


def block_band(by_day, first, end):
    """Exploratory moving two-day blocks retain same-day correlation and quiet days."""
    days = [by_day.get(day, 0.0) for day in range(first // DAY_MS, end // DAY_MS)]
    if len(by_day) < 7 or len(days) < 14:
        return None
    rng = Random(19)
    sample = []
    for _ in range(1000):
        draw = []
        while len(draw) < len(days):
            k = rng.randrange(len(days) - 1)
            draw.extend(days[k : k + 2])
        sample.append(sum(draw[: len(days)]))
    sample.sort()
    return [sample[24], sample[974]]


def summarize(rows, case, policy, start, end):
    paired = [row for row in rows if row["state"] == "paired"]
    filled, pnl, by_day, lift_by_day = [], [], defaultdict(float), defaultdict(float)
    equity = peak = drawdown = 0.0
    for row in paired:
        policies = row["outcomes"][case]
        item = policies[policy]
        pnl.append(item["pnl"])
        if item["state"] == "modeled_fill":
            filled.append(item)
        day = row["signal_at_ms"] // DAY_MS
        by_day[day] += item["pnl"]
        lift_by_day[day] += item["pnl"] - policies["immediate"]["pnl"]
        equity += item["pnl"]
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
    return {
        "paired": len(paired),
        "fills": len(filled),
        "wins": sum(x > 0 for x in pnl),
        "fill_rate": len(filled) / len(paired) if paired else None,
        "net": sum(pnl) if paired else None,
        "per_opportunity": fmean(pnl) if paired else None,
        "net_without_best_trade": sum(pnl) - max([0.0, *pnl]) if paired else None,
        "lift_vs_immediate": sum(lift_by_day.values()) if paired else None,
        "realized_drawdown": drawdown if paired else None,
        "net_band": block_band(by_day, start, end),
        "lift_band": block_band(lift_by_day, start, end),
        "active_days": len(
            {
                row["signal_at_ms"] // DAY_MS
                for row in paired
                if row["outcomes"][case][policy]["state"] == "modeled_fill"
            }
        ),
    }


def calibration(rows, start, end):
    total = {
        policy: summarize(rows, "stress", policy, start, end) for policy in POLICIES
    }
    weeks = {}
    for option in POLICIES:
        weeks[option] = [
            summarize(
                [r for r in rows if left <= r["signal_at_ms"] < right],
                "stress",
                option,
                left,
                right,
            )
            for left in range(start, end, WEEK_MS)
            for right in (min(end, left + WEEK_MS),)
        ]
    viable = [
        policy
        for policy in ("wait_one", "retracement")
        if total[policy]["fills"] >= 12
        and total[policy]["net_without_best_trade"] > 0
        and all(
            w["net"] is not None and w["net"] > 0 and w["lift_vs_immediate"] > 0
            for w in weeks[policy]
        )
    ]
    picked = (
        max(viable, key=lambda p: min(w["lift_vs_immediate"] for w in weeks[p]))
        if viable
        else "skip"
    )
    return {
        "selected": picked,
        "candidate_totals": total,
        "candidate_weeks": weeks,
        "coverage": dict(Counter(r["state"] for r in rows)),
    }


def holdout(rows, choice, start, end):
    metrics = {
        case: {policy: summarize(rows, case, policy, start, end) for policy in POLICIES}
        for case in COSTS
    }
    stress = metrics["stress"][choice]
    evidence = (
        stress["paired"] >= 25 and stress["fills"] >= 15 and stress["active_days"] >= 10
    )
    positive = (
        evidence
        and all(
            (band is not None and band[0] > 0)
            for band in (stress["net_band"], stress["lift_band"])
        )
        and stress["net_without_best_trade"] > 0
    )
    verdict = (
        "no_calibration_candidate"
        if choice == "skip"
        else "insufficient_sample"
        if not evidence
        else "candidate_for_quote_validation"
        if positive
        else "failed_cost_or_robustness_screen"
    )
    return {
        "coverage": dict(Counter(r["state"] for r in rows)),
        "cases": metrics,
        "verdict": verdict,
    }
