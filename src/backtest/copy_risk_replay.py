"""Fail-closed matched replay of observable copy guard and book predicates."""
from functools import lru_cache
from hashlib import sha256
from math import isfinite
from pathlib import Path

from src.analysis.trade_analytics import money_verdict
from src.backtest.research_counterfactual import ENTRY, HOUR, SYMBOLS

STAGE = "copy_risk_snapshot_v1"
UNREPLAYED = ("regime_forecaster", "firewall", "rotation", "sizing", "order_admission")
LIMITS = {"judge_after", "losing_t"}


@lru_cache(maxsize=1)
def code_digest():
    base = Path(__file__).resolve().parents[2]
    h = sha256()
    for filename in ("src/backtest/copy_risk_replay.py", "src/trading/copy_trader.py",
                     "src/analysis/trade_analytics.py"):
        h.update(filename.encode()+b"\0"+(base/filename).read_text(encoding="utf-8").encode()+b"\0")
    return h.hexdigest()


def _number(value, low, high):
    return type(value) in (int, float) and low <= value <= high and isfinite(value)


def _count(value, maximum):
    return type(value) is int and 0 <= value <= maximum


def replay_guard(receipt):
    settings, metrics = receipt["settings"], receipt["metrics"]
    if (set(settings) != LIMITS or type(settings["judge_after"]) is not int or not 1 <= settings["judge_after"] <= 10000
            or not _number(settings["losing_t"], 0, 100)
            or not _count(metrics["count"], 250)
            or not _number(metrics["avg_return"], -1e6, 1e6)
            or not _number(metrics["error"], 0, 1e6)):
        raise ValueError("invalid source guard inputs")
    verdict = money_verdict(**metrics, **settings)
    return "blocked" if verdict == "losing" else verdict


def _known_block(receipt):
    signal, book = receipt["signal"],receipt["book"]
    if signal["source_gate"] in ("truncated_source","source_blocklist"):
        return signal["source_gate"]
    if not _number(signal["price"],-1e15,1e15):
        return None
    if signal["price"] <= 0:
        return "invalid_entry_price"
    # Rotation or another candidate may change the book before entry.
    if receipt["single_signal"] is not True or receipt["rotation_enabled"] is not False:
        return None
    if (not all(_count(book[key],1000) for key in ("total","copy_count","coin_count","opposite_count","copy_cap"))
            or not (book["opposite_count"] <= book["coin_count"] <= book["total"])
            or book["copy_count"] > book["total"] or type(book["same_copy"]) is not bool):
        raise ValueError("invalid paper book inputs")
    if book["copy_cap"] and book["copy_count"] >= book["copy_cap"]:
        return "copy_position_cap"
    if book["same_copy"]:
        return "duplicate_copy"
    if book["opposite_count"]:
        return "conflicting_side"
    if book["coin_count"] >= 5:
        return "coin_position_cap"
    return None


def compare(row, event, *, expected_code=None):
    """Return disparity plus a tape row; absent or conflicting proof cannot authorize a fill."""
    out = {**row, "unchanged_gates":"unknown"}
    if event is None:
        return "missing_capture", out
    try:
        recorded, receipt = event
        hour, decision, selected = row["hour"], row["decision_ms"], row["selection_ms"]
        sig = receipt["signal"]
        if (any(type(t) is not int for t in (hour,decision,recorded,selected))
                or hour % HOUR or not hour*1000<=decision<=recorded<=selected<(hour+ENTRY)*1000
                or receipt["code"] != (expected_code or code_digest())
                or receipt["paper_only"] is not True or sig["coin"] not in SYMBOLS
                or (sig["coin"],sig["side"],sig["confidence"])!=(row["coin"],row["side"],row["confidence"])):
            return "unbound_capture", out
        if receipt["status"] not in ("healthy","blocked","insufficient"):
            return "policy_unmeasured", out
        status = replay_guard(receipt)
        if status != receipt["status"]:
            return "guard_disagreement", out
        expected = "underperformance_only" if status=="blocked" else "allowed"
        if row["guard"] != expected:
            return ("guard_disagreement" if row["guard"] in ("allowed","underperformance_only")
                    else "observed_guard_unverified"), out
        reason = _known_block(receipt)
    except (ArithmeticError, KeyError, TypeError, ValueError, OSError):
        return "invalid_capture", out
    if expected=="underperformance_only":
        if reason:
            return "off_still_blocked", {**out,"unchanged_gates":"blocked","shadow_reason":reason}
        return "off_dynamic_gates_unmeasured", out
    if row["unchanged_gates"]=="passed":
        if reason:
            return "admission_disagreement", out
        return "verified_unchanged_admission", {**out,"unchanged_gates":"passed"}
    if row["unchanged_gates"]=="blocked":
        return "verified_unchanged_block", {**out,"unchanged_gates":"blocked"}
    return "admission_unmeasured", out
