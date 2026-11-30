"""Preregistered matched controls and research gates for the quote shadow."""

from math import fsum, log

from src.backtest.slow_trend_forward import STRESS, execution, replay
from src.backtest.slow_trend_study import BAR, DAY, HOLD, weekly_band

PROTOCOL = "slow_trend_forward_scorecard_v1"
MIN_CLOSES = 30
MIN_PAIRS = 20
MIN_COVERAGE = 0.95


def match(rows, trace, start):
    used = set()
    signal_windows = set()
    pairs = {}
    for item in trace:
        if item["state"] != "entry_observed":
            continue
        target, side = item["slot"], item["side"]
        signal_windows.update(range(target, target + (HOLD + 1) * BAR, BAR))
        origin = rows[target]["prior_range_fraction"]
        eligible = []
        if not origin or origin <= 0:
            continue
        for at in range(max(start, target - 30 * DAY), target - HOLD * BAR, BAR):
            out = at + HOLD * BAR
            if at % DAY != target % DAY:
                continue
            candidate, after = rows.get(at, {}), rows.get(out, {})
            vol = candidate.get("prior_range_fraction")
            if (
                candidate.get("signal") != 0
                or candidate.get("trend") != side
                or not vol
                or not 2 / 3 <= vol / origin <= 1.5
                or not candidate.get("quote")
                or not after.get("quote")
            ):
                continue
            span = range(at, out + BAR, BAR)
            if any(t in signal_windows or t in used for t in span):
                continue
            eligible.append((abs(log(vol / origin)), -at, at))
        if eligible:
            chosen = min(eligible)[2]
            pairs[target] = chosen
            used.update(range(chosen, chosen + (HOLD + 1) * BAR, BAR))
    return pairs


def score_coin(records, funding, start, through, end):
    current, trace = replay(records, funding, start, through, end)
    pairs = match(records, trace, start)
    measured = []
    paired = []
    for item in trace:
        if item["state"] != "exit_observed":
            continue
        value = item["stress"]
        if value is None or value["net"] is None:
            continue
        slot = item["entry_slot"]
        measured.append({"decision_ms": slot, "net": value["net"]})
        if slot not in pairs:
            continue
        control = pairs[slot]
        baseline = execution(
            records[control]["quote"],
            records[control + HOLD * BAR]["quote"],
            item["side"],
            funding,
            STRESS,
        )
        if baseline is not None and baseline["net"] is not None:
            paired.append(
                {
                    "decision_ms": slot,
                    "control_ms": control,
                    "control_net": baseline["net"],
                    "signal_net": value["net"],
                    "lift": value["net"] - baseline["net"],
                }
            )
    values = [item["net"] for item in measured]
    ex_best = fsum(values) - max([0.0, *values]) if values else None
    band = weekly_band(measured, start, through + BAR, lambda r: r["net"])
    lift_band = weekly_band(paired, start, through + BAR, lambda r: r["lift"])
    coverage = current["coverage"]
    due = coverage.get("expected_slots", 0)
    books = coverage.get("usable_books", 0)
    ready = len(values) >= MIN_CLOSES and len(paired) >= MIN_PAIRS
    clean = (
        bool(due)
        and books / due >= MIN_COVERAGE
        and (due - coverage.get("unmeasured_signals", 0)) / due >= MIN_COVERAGE
        and not current["unresolved_exit"]
        and current["awaiting_funding"] == 0
        and len(values) == current["exits_observed"]
    )
    positive = (
        ex_best is not None
        and ex_best > 0.0
        and band is not None
        and band[0] > 0
        and lift_band is not None
        and lift_band[0] > 0
    )
    health = []
    if through >= start:
        latest = records.get(through, {})
        if not latest.get("quote") or latest.get("signal") is None:
            health.append(("capture_gap", through))
    health.extend(
        ("unresolved_exit", row["exit_slot"])
        for row in trace
        if row["state"] == "unresolved_exit"
    )
    return {
        **current,
        "cash": 0.0,
        "stress_without_best": ex_best,
        "matched": len(paired),
        "matching_plans": len(pairs),
        "control_net": fsum(r["control_net"] for r in paired) if paired else None,
        "matched_lift": fsum(r["lift"] for r in paired) if paired else None,
        "stress_band": band,
        "matched_lift_band": lift_band,
        "verdict": (
            "Insufficient evidence"
            if not ready
            else "Incomplete capture"
            if not clean
            else "Research review only"
            if positive
            else "Did not pass"
        ),
        "paper_approval": False,
        "live_approval": False,
    }, health
