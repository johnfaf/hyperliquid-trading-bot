"""Review copy execution using point-in-time wallet evidence and verified paper records."""

from collections import Counter, defaultdict
from contextlib import closing
from datetime import timedelta
from math import fsum, isfinite
import re
from statistics import median

from src.data.decision_coverage import open_readonly
from src.discovery.wallet_automation_evidence import (
    COPY_OBSERVATION,
    aware_time,
    copy_evidence_group,
)
from src.learning.strategy_evidence import _outcome
from src.trading.paper_reporting import fields
from src.trading.trade_decision_memory import number

PROTOCOL = "copy_execution_review_v1"
DAYS = 7
MAX_ROWS = 20_000
REFERENCE_NOTIONAL = 75.0
GROUPS = (
    ("unverified", "Unverified"),
    ("low_evidence", "Low automation evidence"),
    ("automation_signals", "Automation signals"),
    ("detector_flagged", "Detector flagged"),
)
SOURCE_KEY = re.compile(r"copy_trade:0x[0-9a-f]{40}")


def funnel(db, start, end):
    total = links = underperforming = 0
    for status, why, n, linked in db.execute(
        """
        SELECT final_status,
               CASE WHEN lower(rejection_reason) LIKE 'recent copy_trade trades are underperforming%'
                    THEN 1 ELSE 0 END,
               count(*), count(paper_trade_id)
        FROM decision_snapshots
        WHERE created_at>=? AND created_at<? AND source='copy_trade'
        GROUP BY 1,2
    """,
        (start, end),
    ):
        total += n
        links += linked
        if status == "copy_prescreen_rejected" and why:
            underperforming += n
    return {
        "attempts": total,
        "paper_links": links,
        "performance_guard": underperforming,
    }


def adverse(reference, price, side):
    ref, px = number(reference), number(price)
    if ref is None or px is None or min(ref, px) <= 0:
        return None
    bps = (px / ref - 1) * (10_000 if side == "long" else -10_000)
    return bps if isfinite(bps) else None


def measure(db, decision, now):
    meta = fields(decision["metadata"])
    observed = aware_time(meta.get("observed_utc"))
    created = aware_time(decision["decision_utc"])
    captured = aware_time(decision["captured_utc"])
    key, side = decision["source_key"], decision["side"]
    if (
        not isinstance(key, str)
        or not SOURCE_KEY.fullmatch(key)
        or side not in {"long", "short"}
        or None in (observed, created, captured)
        or not observed <= created <= captured <= now
        or captured - observed > timedelta(minutes=5)
    ):
        return None
    group = copy_evidence_group(fields(meta.get("wallet")), observed)
    mid = meta.get(
        "observed_mid"
    )  # A source-price fallback is never booked as a quote.
    result = {"group": group, "wallet": key, "opened": False, "closed": False}
    if meta.get("recent_poll") is True:
        result["source_drift"] = adverse(meta.get("source_ref"), mid, side)
    trade_id = decision["paper_trade_id"]
    if trade_id is None or decision["firewall_decision"] != "approved":
        return result
    rows = db.execute(
        "SELECT decision_id FROM decision_snapshots WHERE paper_trade_id=? LIMIT 2",
        (trade_id,),
    ).fetchall()
    if len(rows) != 1 or rows[0]["decision_id"] != decision["decision_id"]:
        return result
    trade = db.execute("SELECT * FROM paper_trades WHERE id=?", (trade_id,)).fetchone()
    if (
        trade is None
        or trade["status"] not in ("open", "closed")
        or trade["coin"] != decision["coin"]
        or trade["side"] != side
    ):
        return result
    book = fields(trade["metadata"])
    opened = aware_time(trade["opened_at"])
    if (
        opened is None
        or not captured <= opened <= now
        or book.get("decision_id") != decision["decision_id"]
        or book.get("source") != "copy_trade"
        or book.get("source_key") != key
    ):
        return result
    result.update(
        opened=True,
        delay=(opened - observed).total_seconds(),
        paper_drift=adverse(mid, trade["entry_price"], side),
    )
    if trade["status"] != "closed":
        return result
    result["closed"] = True
    closed = aware_time(trade["closed_at"])
    if closed is None or not opened < closed <= now:
        return result
    outcome, _ = _outcome(trade, book)
    if outcome is not None:
        notional = (
            float(trade["entry_price"])
            * float(trade["size"])
            * float(trade["leverage"])
        )
        if isfinite(notional) and notional > 0:
            net, stress = (
                value / notional * REFERENCE_NOTIONAL for value in outcome[:2]
            )
            if isfinite(net) and isfinite(stress):
                result.update(net=net, stressed_net=stress)
    return result


def aggregate(group, rows):
    def metric(key):
        values = [row[key] for row in rows if row.get(key) is not None]
        return len(values), median(values) if values else None

    source_n, source_bps = metric("source_drift")
    paper_n, paper_bps = metric("paper_drift")
    delay_n, delay_s = metric("delay")
    scored = [row for row in rows if "net" in row]
    return {
        "group": group,
        "attempts": len(rows),
        "wallets": len({row["wallet"] for row in rows}),
        "opened": sum(row["opened"] for row in rows),
        "closed": sum(row["closed"] for row in rows),
        "source_n": source_n,
        "source_bps": source_bps,
        "paper_n": paper_n,
        "paper_bps": paper_bps,
        "delay_n": delay_n,
        "delay_s": delay_s,
        "verified_closes": len(scored),
        "net": fsum(row["net"] for row in scored) if scored else None,
        "stressed_net": fsum(row["stressed_net"] for row in scored) if scored else None,
    }


def review(path, now):
    since = now - timedelta(days=DAYS)
    counts, analyzed = Counter(), defaultdict(list)
    with closing(open_readonly(path)) as db:
        db.execute("BEGIN")
        start, cutoff = since.isoformat(), now.isoformat()
        intake = funnel(db, start, cutoff)
        rows = db.execute(
            """
            SELECT d.decision_id,d.created_at AS decision_utc,d.source_key,d.side,d.coin,
                   d.firewall_decision,d.paper_trade_id,e.created_at AS captured_utc,e.metadata
            FROM decision_stage_events e
            JOIN decision_snapshots d ON d.decision_id=e.decision_id
            WHERE e.stage=? AND e.status='observed' AND e.created_at>=? AND e.created_at<?
              AND d.created_at>=? AND d.created_at<? AND d.source='copy_trade'
            LIMIT ?
        """,
            (COPY_OBSERVATION, start, cutoff, start, cutoff, MAX_ROWS + 1),
        ).fetchall()
        if len(rows) > MAX_ROWS:
            raise ValueError("copy receipt report exceeds read limit")
        seen = Counter(row["decision_id"] for row in rows)
        for row in rows:
            if seen[row["decision_id"]] != 1:
                counts["duplicate"] += 1
                continue
            result = measure(db, row, now)
            if result is None:
                counts["invalid"] += 1
                continue
            analyzed[result["group"]].append(result)
    groups = [aggregate(label, analyzed[key]) for key, label in GROUPS]
    return {
        "protocol": PROTOCOL,
        "reported_utc": now.isoformat(),
        "window_days": DAYS,
        "paper_approval": False,
        "live_approval": False,
        "intake": intake,
        "events": sum(len(rows) for rows in analyzed.values()),
        "event_issues": dict(counts),
        "groups": groups,
    }
