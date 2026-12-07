"""Fail-closed matched replay of observable copy guard and book predicates."""
from functools import lru_cache
from hashlib import sha256
from math import comb, isfinite
from pathlib import Path

from src.analysis.trade_analytics import source_status_from_pvalue
from src.backtest.research_counterfactual import ENTRY, HOUR, SYMBOLS

STAGE = "copy_risk_snapshot_v1"
UNREPLAYED = ("regime_forecaster", "wallet_side_policy", "firewall", "rotation", "sizing", "order_admission")
LIMITS = {"min_trades", "degrade_win_rate", "block_win_rate", "block_net_pnl"}


@lru_cache(maxsize=1)
def code_digest():
    base = Path(__file__).resolve().parents[2]
    h = sha256()
    for filename in ("src/backtest/copy_risk_replay.py", "src/trading/copy_trader.py",
                     "src/analysis/trade_analytics.py", "src/analysis/strategy_scorer.py"):
        h.update(filename.encode()+b"\0"+(base/filename).read_text(encoding="utf-8").encode()+b"\0")
    return h.hexdigest()


def _number(value, low, high):
    return type(value) in (int, float) and low <= value <= high and isfinite(value)


def _count(value, maximum):
    return type(value) is int and 0 <= value <= maximum


def replay_guard(receipt):
    settings, metrics = receipt["settings"], receipt["metrics"]
    if (set(settings) != LIMITS or not 1 <= settings["min_trades"] <= 10000
            or type(settings["min_trades"]) is not int
            or not _number(settings["degrade_win_rate"], 0, 1)
            or not _number(settings["block_win_rate"], 0, 1)
            or not _number(settings["block_net_pnl"], -1e12, 1e12)
            or not _count(metrics["count"], 250)
            or not _number(metrics["win_rate"], 0, 1)
            or not _number(metrics["net_pnl"], -1e12, 1e12)):
        raise ValueError("invalid source guard inputs")
    n, wr = metrics["count"], metrics["win_rate"]
    pvalue = None
    if n >= settings["min_trades"]:
        wins = round(n * wr)
        tail = min(wins,n-wins)
        pvalue = min(1., 2 * sum(comb(n,k) for k in range(tail+1)) / (2**n))
        recorded = metrics.get("win_rate_pvalue")
        if not _number(recorded,0,1) or abs(round(pvalue, 4)-recorded) > 1e-8:
            raise ValueError("no matching significance calculation")
    return source_status_from_pvalue(
        count=n, win_rate=wr, net_pnl=metrics["net_pnl"], pvalue=pvalue, **settings,
    )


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
        if receipt["status"] not in ("healthy","blocked","degraded","insufficient"):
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
