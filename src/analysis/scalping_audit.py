"""BTC paper-scalping cost and concentration review, with a separate entry funnel."""
from collections import Counter, defaultdict
from contextlib import closing
from datetime import timedelta
from math import fsum
from pathlib import Path
import sqlite3

from src.data.decision_coverage import open_readonly
from src.learning.strategy_evidence import MIN_CLOSES, MIN_DAYS, STRESS_BPS, _outcome
from src.trading.copy_shadow_report import clean_close
from src.trading.paper_reporting import fields, finite, timestamp

MAX_ROWS = 12_000


def concentration(values):
    """Drop the largest positive close or the best positive UTC day separately."""
    if not values:
        return {"n": 0, "days": 0, "net": None, "without_best": None, "without_best_day": None}
    by_day = defaultdict(list)
    for day, pnl in values:
        by_day[day].append(pnl)
    amounts = [pnl for _, pnl in values]
    net = fsum(amounts)
    return {"n": len(amounts), "days": len(by_day), "net": net,
            "without_best": net - max(0., max(amounts)),
            "without_best_day": net - max(0., max(fsum(day) for day in by_day.values()))}


def _summarize(closes):
    values, stressed, checked, excluded, counts, costs = [], [], [], Counter(), Counter(), defaultdict(list)
    for row in closes:
        meta = fields(row["metadata"])
        if not clean_close(meta):
            excluded["reconciliation_or_tainted"] += 1
            continue
        pnl, close = finite(row["pnl"]), timestamp(row["closed_at"])
        if pnl is None or close is None:
            excluded["invalid_pnl_or_close_time"] += 1
            continue
        values.append((close.date(), pnl))
        for key in ("total_fees_paid", "total_slippage_cost", "funding_accrued"):
            value = finite(meta.get(key))
            if value is not None and (key == "funding_accrued" or value >= 0):
                costs[key].append(value)
        entry, exit_price, size, leverage = (finite(row[k]) for k in ("entry_price", "exit_price", "size", "leverage"))
        if None not in (entry, exit_price, size, leverage) and min(entry, exit_price, size, leverage) > 0:
            extra = finite((entry + exit_price) * size * leverage * STRESS_BPS / 20_000)
            if extra is not None:
                stressed.append((close.date(), pnl - extra))
        validated, issue = _outcome(row, meta)
        if issue:
            counts[issue] += 1
        else:
            checked.append((close.date(), validated[1]))
    net, stress, verified = map(concentration, (values, stressed, checked))
    if net["n"] == 0:
        evidence = "No usable closes"
    elif verified["n"] != net["n"] or excluded["invalid_pnl_or_close_time"]:
        evidence = "Incomplete modeled cost evidence"
    elif verified["n"] < MIN_CLOSES or verified["days"] < MIN_DAYS:
        evidence = "Insufficient sample"
    elif min(verified["net"], verified["without_best"], verified["without_best_day"]) <= 0:
        evidence = "Does not beat cash under stress or concentration checks"
    else:
        evidence = "Research follow-up only"
    return {"net": net, "stress": stress, "verified_stress": verified, "excluded": dict(excluded),
            "cost_issues": dict(counts), "costs": {key: {"n": len(vals), "sum": fsum(vals)}
                                                   for key, vals in costs.items()},
            "evidence": evidence}


def _candidate_funnel(db, window):
    rows = db.execute("""
        SELECT s.source,s.source_key,s.final_status,s.paper_trade_id,s.updated_at,
               p.opened_at AS linked_opened_at
        FROM decision_snapshots s LEFT JOIN paper_trades p ON p.id=s.paper_trade_id AND p.coin=s.coin
        WHERE s.coin='BTC' AND (s.strategy_type='scalping' OR s.source_key='strategy:scalping')
          AND julianday(s.created_at)>=julianday(?) AND julianday(s.created_at)<julianday(?)
        ORDER BY s.created_at,s.decision_id LIMIT ?
    """, (*window, MAX_ROWS+1)).fetchall()
    if len(rows) > MAX_ROWS:
        return None
    groups = defaultdict(Counter)
    end = timestamp(window[1])
    for row in rows:
        route = _route(row["source"], row["source_key"])
        status = row["final_status"] or ""
        opened, updated = timestamp(row["linked_opened_at"]), timestamp(row["updated_at"])
        if row["paper_trade_id"] is not None and opened is not None and opened < end:
            bucket = "linked_paper_open"
        elif updated is None or updated >= end:
            bucket = "unresolved"
        elif status.endswith("_rejected") or status in {"rejected", "calibration_quarantined"}:
            bucket = "rejected"
        elif status in {"paper_open_failed", "rotation_victim_close_failed"}:
            bucket = "paper_execution_failed"
        else:
            bucket = "unresolved"
        groups[route][bucket] += 1
    return {route: {"total": sum(counts.values()), **counts} for route, counts in groups.items()}


def _route(source, key, route=None):
    if source in ("arena", "arena_champion") or route == "arena_champion" or str(key).startswith("arena_champion:"):
        return "Arena champion"
    if source == "strategy" or route == "strategy" or key == "strategy:scalping":
        return "Direct strategy"
    return "Unattributed route"


def audit(path, *, now, days=30, immutable=False):
    """Close and candidate windows are independent; do not use them as a fill ratio."""
    if not 1 <= days <= 90 or now.utcoffset() is None:
        raise ValueError("provide an aware clock and a 1-90 day window")
    start, end = (now - timedelta(days=days)).isoformat(), now.isoformat()
    report = {"available": False, "issue": "ledger_unavailable", "start": start, "end": end,
              "days": days, "round_trip_bps": STRESS_BPS, "cohorts": [], "candidates": None,
              "broker_execution_measured": False, "live_approved": False}
    try:
        path = Path(path)
        conn = (sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True, timeout=2)
                if immutable else open_readonly(path))
        with closing(conn) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
            rows = db.execute("""
                SELECT id,side,opened_at,closed_at,pnl,entry_price,exit_price,size,leverage,metadata
                FROM paper_trades WHERE status='closed' AND coin='BTC'
                  AND julianday(closed_at)>=julianday(?) AND julianday(closed_at)<julianday(?)
                ORDER BY closed_at,id LIMIT ?
            """, (start, end, MAX_ROWS+1)).fetchall()
            if len(rows) > MAX_ROWS:
                return {**report, "issue": "window_limit"}
            try:
                report["candidates"] = _candidate_funnel(db, (start, end))
            except sqlite3.Error:
                pass
    except (OSError, sqlite3.Error):
        return report
    groups = defaultdict(list)
    for row in rows:
        meta = fields(row["metadata"])
        key = meta.get("source_key")
        if meta.get("strategy_type") != "scalping" and key != "strategy:scalping":
            continue
        route = _route(meta.get("source"), key, fields(meta.get("entry_decision")).get("route"))
        side = row["side"] if row["side"] in {"long", "short"} else "unknown"
        groups[route, side].append(row)
    report.update(available=True, issue=None, cohorts=[
        {"route": route, "side": side, **_summarize(closes)}
        for (route, side), closes in sorted(groups.items())
    ])
    return report
