"""Pair a confirmed retest with the same frozen trend breakout and exit."""

from collections import Counter
from math import fsum

from src.backtest.slow_trend_study import (
    CASES,
    CHANNEL,
    features,
    opportunities,
    priced,
    stats,
    weekly_band,
)

PROTOCOL = "trend_retest_paired_v1"
RETEST_BARS = 3


def retest(bars, first, exit_, side, level):
    """A retest acts only after a completed reclaim and before the common exit."""
    for i in range(first, min(first + RETEST_BARS, exit_ - 1)):
        bar = bars[i]
        if side * (bar.close - level) <= 0:
            return None, "closed_through_level"
        touched = bar.low <= level if side == 1 else bar.high >= level
        if not touched:
            continue
        if side * (bars[i + 1].open - level) <= 0:
            return None, "opening_gap_invalidated"
        return i + 1, "confirmed"
    return None, "expired_without_retest"


def compare_entries(bars, funding, start, end):
    plans, coverage = opportunities(bars, features(bars), start, end)
    rows = []
    for plan in plans:
        first, exit_, side = plan["entry"], plan["exit"], plan["side"]
        channel = bars[first - CHANNEL - 1 : first - 1]
        level = (
            max(b.high for b in channel) if side == 1 else min(b.low for b in channel)
        )
        later, disposition = retest(bars, first, exit_, side, level)
        rows.append(
            {
                "decision_ms": plan["decision_ms"],
                "side": side,
                "level": level,
                "immediate_ms": bars[first].t,
                "retest_ms": bars[later].t if later is not None else None,
                "scheduled_exit_ms": bars[exit_].t,
                "disposition": disposition,
                "immediate": {
                    c: priced(bars, first, exit_, side, funding, c) for c in CASES
                },
                "retest": {
                    c: priced(bars, later, exit_, side, funding, c)
                    if later is not None
                    else {"net": 0.0}
                    for c in CASES
                },
            }
        )
    return {
        "coverage": coverage,
        "outcomes": dict(Counter(row["disposition"] for row in rows)),
        "results": {c: metrics(rows, c, start, end) for c in CASES},
    }, rows


def metrics(rows, case, start, end):
    def lift(row):
        return row["retest"][case]["net"] - row["immediate"][case]["net"]

    filled = [row for row in rows if row["retest_ms"] is not None]
    immediate = stats([{"results": row["immediate"]} for row in rows], case)
    retest_only = stats([{"results": row["retest"]} for row in filled], case)
    same_fills = fsum(lift(row) for row in filled)
    skipped = fsum(lift(row) for row in rows if row["retest_ms"] is None)
    return {
        "opportunities": len(rows),
        "immediate": immediate,
        "retest": retest_only,
        "lift": fsum(lift(row) for row in rows),
        "lift_from_retiming_filled_opportunities": same_fills,
        "lift_from_skips": skipped,
        "retest_net_band": weekly_band(
            rows, start, end, lambda row: row["retest"][case]["net"]
        ),
        "lift_band": weekly_band(rows, start, end, lift),
        "by_side": {
            name: {
                "opportunities": sum(r["side"] == side for r in rows),
                "retest_fills": sum(r["side"] == side for r in filled),
                "immediate": fsum(
                    r["immediate"][case]["net"] for r in rows if r["side"] == side
                ),
                "retest": fsum(
                    r["retest"][case]["net"] for r in rows if r["side"] == side
                ),
            }
            for name, side in (("long", 1), ("short", -1))
        },
    }


def assess(calibration, held):
    dev = calibration["BTCUSDT"]["results"]["stress"]
    btc = held["BTCUSDT"]["results"]["stress"]
    eth = held["ETHUSDT"]["results"]["stress"]
    checks = {
        "positive_btc_calibration_and_lift": dev["retest"]["without_best"] > 0.0
        and dev["lift"] > 0.0,
        "btc_has_at_least_15_retest_fills": btc["retest"]["closed"] >= 15,
        "btc_positive_without_top_retest_winner": btc["retest"]["without_best"] > 0.0,
        "btc_positive_lower_bounds_on_net_and_lift": all(
            b is not None and b[0] > 0.0
            for b in (btc["retest_net_band"], btc["lift_band"])
        ),
        "eth_positive_without_top_winner_and_improved": eth["retest"]["without_best"]
        > 0.0
        and eth["lift"] > 0.0,
    }
    return {
        "checks": checks,
        "verdict": "candidate_for_venue_validation"
        if all(checks.values())
        else "not_qualified",
        "paper_approval": False,
        "live_approval": False,
    }
