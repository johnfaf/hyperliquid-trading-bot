"""Read-only funding evidence checks for the paper research page."""
from collections import Counter, defaultdict
from contextlib import closing
from datetime import timedelta
from pathlib import Path
import re
import sqlite3

from src.trading.funding_gap_diagnostics import diagnose_missing, frozen_missing_hours, settlement_rows
from src.trading.paper_funding import FundingLedger, HOUR, MODEL, hours_between, ledger_path, millis, verified_cost
from src.trading.paper_reporting import fields, timestamp
from src.trading.trade_decision_memory import number

LIMIT = 2000
GRACE_MS = 5 * 60_000
DIAGNOSE_MAX_HOURS = 6000


def close_result(row, meta):
    coverage = fields(meta.get("funding_coverage"))
    signed = verified_cost(row, coverage)
    if signed is None:
        return "missing_receipt" if coverage.get("state") == "incomplete" else "invalid_receipt"
    pnl, gross, fees, charged = (number(v) for v in (
        row["pnl"], meta.get("gross_pnl_before_fees"), meta.get("total_fees_paid"), meta.get("funding_accrued"),
    ))
    if (None in (pnl, gross, fees, charged) or fees < 0 or abs(signed-charged) > .000051
            or abs(pnl-(gross-fees-signed)) > .011):
        return "cost_mismatch"
    return "verified"


def _open(path):
    conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=2)
    conn.row_factory = sqlite3.Row
    return conn


def _diagnose(path, gaps, instant):
    by_coin = defaultdict(list)
    for coin, hour, through in gaps:
        by_coin[coin].append((hour, through))
    counts = Counter()
    try:
        with closing(_open(path)) as db:
            db.execute("BEGIN")
            for coin, rows in by_coin.items():
                first, last = min(row[0] for row in rows), max(row[0] for row in rows)
                oracle, rates = settlement_rows(db, coin, first, last)
                for hour, through in rows:
                    key = diagnose_missing(hour, through, instant, oracle.get(hour), rates.get(hour))
                    counts[key] += 1
    except (sqlite3.Error, OSError):
        return None
    return dict(counts)


def funding_health(path, now, *, days=1, coin=None, strategy_type=None, source=None):
    if type(days) is not int or not 1 <= days <= 30 or now.utcoffset() is None:
        raise ValueError("provide an aware clock and a 1-30 day funding window")
    cutoff = now - timedelta(days=days)
    result = {
        "state": "Ledger unavailable", "available": False, "observed_at": now.isoformat(),
        "window_start": cutoff.isoformat(), "window_days": days, "last_oracle_hour": None,
        "active": 0, "open_due": 0, "pending_hours": 0, "overdue_hours": 0, "invalid_open": 0,
        "cross_hour_closes": 0, "verified_closes": 0, "unverified_closes": 0,
        "modeled_closes": 0, "no_settlement_due_closes": 0, "legacy_cross_hour_closes": 0,
        "close_gap_hours": None, "by_exit": {},
    }
    instant = millis(now)
    ledger = FundingLedger(ledger_path(path))
    columns = "coin, side, size, leverage, opened_at, closed_at, metadata"
    coin_where, params = (" AND coin=?", (coin,)) if coin is not None else ("", ())
    try:
        with closing(_open(path)) as conn:
            conn.execute("BEGIN")
            opened = conn.execute(
                f"SELECT {columns} FROM paper_trades WHERE status='open'{coin_where} LIMIT ?", (*params, LIMIT + 1)
            ).fetchall()
            closed = conn.execute(
                f"SELECT {columns}, pnl FROM paper_trades WHERE status='closed'{coin_where} "
                "AND closed_at>=? AND closed_at<? ORDER BY closed_at DESC LIMIT ?",
                (*params, cutoff.isoformat(), now.isoformat(), LIMIT + 1)
            ).fetchall()
    except (OSError, sqlite3.Error):
        return result
    if max(len(opened), len(closed)) > LIMIT:
        return {**result, "state": "Report limit reached"}

    result["available"] = True
    sidecar_unreadable = False
    if ledger.path.exists():
        try:
            with closing(_open(ledger.path)) as conn:
                result["last_oracle_hour"] = conn.execute(
                    "SELECT max(hour_ms) FROM paper_oracle_samples WHERE hour_ms<=?",
                    ((instant//HOUR+1)*HOUR,),
                ).fetchone()[0]
        except (OSError, sqlite3.Error):
            sidecar_unreadable = True

    def in_scope(meta):
        return ((strategy_type is None or meta.get("strategy_type") == strategy_type)
                and (source is None or meta.get("source") == source))

    for row in opened:
        trade = dict(row)
        meta = fields(trade["metadata"])
        if not in_scope(meta) or meta.get("paper_funding_model") != MODEL:
            continue
        result["active"] += 1
        summary = ledger.position(trade, now=now)
        if summary["state"] not in ("modeled_complete", "incomplete"):
            result["invalid_open"] += 1
            continue
        if summary["missing_hours"] or summary["receipts"]:
            result["open_due"] += 1
        for hour in summary["missing_hours"]:
            key = "overdue_hours" if instant-hour >= GRACE_MS else "pending_hours"
            result[key] += 1
    gaps, capped = [], False
    for row in closed:
        meta = fields(row["metadata"])
        if not in_scope(meta):
            continue
        ended = timestamp(row["closed_at"])
        if ended is None or not cutoff <= ended < now:
            continue
        began, through = millis(row["opened_at"]), millis(row["closed_at"])
        hours = hours_between(began, through)
        if meta.get("paper_funding_model") != MODEL:
            result["legacy_cross_hour_closes"] += (
                began is not None and through is not None and began//HOUR < through//HOUR
            )
            continue
        result["modeled_closes"] += 1
        if hours == []:
            result["no_settlement_due_closes"] += 1
            continue
        result["cross_hour_closes"] += 1
        reason = meta.get("close_reason") or fields(meta.get("exit_decision")).get("reason")
        reason = reason if isinstance(reason, str) and re.fullmatch("[a-z0-9_]{1,48}", reason) else "unrecorded_or_other"
        if len(result["by_exit"]) >= 20 and reason not in result["by_exit"]:
            reason = "unrecorded_or_other"
        group = result["by_exit"].setdefault(reason, {"verified": 0, "missing_receipt": 0, "invalid_receipt": 0, "cost_mismatch": 0})
        outcome = close_result(row, meta)
        group[outcome] += 1
        key = "verified_closes" if outcome == "verified" else "unverified_closes"
        result[key] += 1
        if outcome == "missing_receipt" and not capped:
            missing = frozen_missing_hours(row, meta)
            if len(gaps)+len(missing) > DIAGNOSE_MAX_HOURS:
                capped = True
            else:
                gaps.extend((row["coin"], hour, through) for hour in missing)

    if not capped:
        result["close_gap_hours"] = _diagnose(ledger.path, gaps, instant) if gaps else {}
    if sidecar_unreadable:
        state = "Funding sidecar unreadable"
    elif result["overdue_hours"] or result["unverified_closes"] or result["invalid_open"]:
        state = "Evidence gaps"
    elif result["pending_hours"]:
        state = "Waiting for published rates"
    elif result["verified_closes"]:
        state = "Funded closes verified"
    elif result["open_due"]:
        state = "Open settlements measured"
    else:
        state = "No cross-hour closes measured"
    return {**result, "state": state}
