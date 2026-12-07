#!/usr/bin/env python3
"""Collect scheduled, no-order evidence for the matched copy-guard study."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_copy_forward import l2, quote
from src.backtest.research_counterfactual import ENTRY, EXIT, GRACE, HOUR, PROTOCOL, SYMBOLS
from src.data.decision_coverage import open_readonly
from src.discovery.wallet_automation_evidence import COPY_OBSERVATION, aware_time
from src.learning.research_trials import canonical

STATE = "copy-guard-capture.sqlite3"
WINDOW = 28 * 24 * HOUR
SELECTION = 600
SLOTS = {"selection": SELECTION, "entry": ENTRY, "exit": EXIT}
MAX_CANDIDATES = 300
GUARD_REASON = "recent copy_trade trades are underperforming ("
DOWNSTREAM = {
    ("firewall_prescreen", "firewall_prescreen_rejected"),
    ("firewall_execution", "firewall_execution_rejected"),
    ("rotation", "rotation_rejected"),
    ("paper_execution", "copy_entry_rejected"),
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS capture_plan (
    id INTEGER PRIMARY KEY CHECK(id=1), start INTEGER NOT NULL, protocol_digest TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS capture_events (
    hour INTEGER NOT NULL, phase TEXT NOT NULL, seen_ms INTEGER NOT NULL, body TEXT NOT NULL,
    PRIMARY KEY(hour, phase)
);
"""


def utc_now():
    return datetime.now(UTC)


def iso(unix):
    return datetime.fromtimestamp(unix, UTC).isoformat()


def millis(time):
    return int(time.timestamp() * 1000)


def protocol_digest():
    paths = ("scripts/collect_copy_guard_evidence.py", "scripts/run_copy_forward.py",
             "src/backtest/research_counterfactual.py", "src/backtest/copy_forward.py",
             "src/discovery/wallet_automation_evidence.py")
    return sha256(canonical({name: sha256((ROOT/name).read_text(encoding="utf-8").encode()).hexdigest()
                             for name in paths}).encode()).hexdigest()


def _object(raw):
    try:
        value = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


def _classify(db, decision, created, seen):
    ref = decision["decision_id"]
    updated = aware_time(decision["updated_at"])
    if updated is None or not created <= updated <= seen or decision["live_order_id"] is not None:
        return "unknown", "unknown", "terminal_state_unverified"
    status = decision["final_status"]
    events = db.execute("""
        SELECT stage,status,reason,created_at,substr(metadata,1,16384) AS metadata
        FROM decision_stage_events
        WHERE decision_id=? AND created_at>=? AND created_at<=? AND status IN (?, 'paper_opened')
        ORDER BY created_at,event_id LIMIT 17
    """, (ref, created.isoformat(), seen.isoformat(), status)).fetchall()
    if len(events) > 16:
        return "unknown", "unknown", "ambiguous_stage_history"
    if status == "copy_prescreen_rejected":
        reason = decision["why"] or ""
        if (isinstance(reason,str) and reason.lower().startswith(GUARD_REASON) and any(
            (e["stage"], e["status"], e["reason"]) == ("copy_prescreen", status, reason) for e in events
        )):
            return "underperformance_only", "unknown", "downstream_not_run"
    if any((e["stage"], e["status"]) in DOWNSTREAM and e["status"] == status for e in events):
        return "allowed", "blocked", "observed_downstream_rejection"

    trade_id = decision["paper_trade_id"]
    if (status in ("paper_opened", "paper_closed") and decision["firewall_decision"] == "approved"
            and type(trade_id) is int and trade_id > 0):
        links = db.execute(
            "SELECT decision_id FROM decision_snapshots WHERE paper_trade_id=? LIMIT 2", (trade_id,)
        ).fetchall()
        if len(links)!=1 or links[0]["decision_id"]!=ref:
            return "unknown", "unknown", "ambiguous_paper_link"
        match = db.execute("""
            SELECT coin,side,opened_at,substr(metadata,1,16384) AS metadata FROM paper_trades WHERE id=?
        """, (trade_id,)).fetchone()
        if match and (match["coin"],match["side"]) == (decision["coin"],decision["side"]):
            opened, meta = aware_time(match["opened_at"]), _object(match["metadata"])
            if (opened and created <= opened <= seen and meta.get("source") == "copy_trade"
                    and meta.get("decision_id") == ref):
                for e in events:
                    stamp = aware_time(e["created_at"])
                    if (e["stage"] == "paper_execution" and e["status"] == "paper_opened"
                            and stamp and opened <= stamp <= seen
                            and _object(e["metadata"]).get("paper_trade_id") == trade_id):
                        return "allowed", "passed", "verified_paper_admission"
    return "unknown", "unknown", "terminal_state_unverified"


def select(path, hour, seen):
    # Start from the immutable observation event, not a later paper outcome.
    with closing(open_readonly(path)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        rows = db.execute("""
            SELECT d.decision_id,d.coin,d.side,d.raw_confidence,d.created_at,d.updated_at,
                   d.final_status,substr(d.rejection_reason,1,2048) AS why,d.live_order_id,
                   d.paper_trade_id,d.firewall_decision,e.created_at AS captured,
                   substr(e.metadata,1,16384) AS observation
            FROM decision_stage_events e
            JOIN decision_snapshots d ON d.decision_id=e.decision_id
            WHERE e.stage=? AND e.status='observed' AND e.created_at>=? AND e.created_at<?
              AND d.created_at>=? AND d.created_at<? AND d.source='copy_trade' AND d.coin IN (?,?,?)
            ORDER BY d.created_at,d.decision_id,e.created_at,e.event_id LIMIT ?
        """, (COPY_OBSERVATION, iso(hour), iso(hour+SELECTION), iso(hour), iso(hour+SELECTION),
              *SYMBOLS, MAX_CANDIDATES+1)).fetchall()
        if len(rows) > MAX_CANDIDATES:
            return {"status":"candidate_budget_exceeded"}
        for d in rows:
            ref, confidence = d["decision_id"], d["raw_confidence"]
            receipt = _object(d["observation"])
            observed = aware_time(receipt.get("observed_utc"))
            created, captured = aware_time(d["created_at"]), aware_time(d["captured"])
            if (not isinstance(ref,str) or not 0 < len(ref) <= 256 or d["side"] not in ("long","short")
                    or type(confidence) not in (int,float) or not isfinite(confidence) or not 0<=confidence<=1
                    or receipt.get("recent_poll") is not True or None in (observed,created,captured)
                    or not observed<=created<=captured<=seen
                    or not hour*1000<=millis(created)<(hour+SELECTION)*1000
                    or not 0<=(captured-observed).total_seconds()<=300):
                continue
            guard, gates, basis = _classify(db,d,created,seen)
            return {"status":"selected","basis":basis,"candidate":{
                "hour":hour,"state":"candidate","decision_ms":millis(created),"coin":d["coin"],
                "side":d["side"],"source":"copy_trade","confidence":confidence,"guard":guard,
                "unchanged_gates":gates,"decision_ref":sha256(ref.encode()).hexdigest(),
            }}
    return {"status":"no_verifiable_observation"}


def connect(path, *, write=False):
    if path.name != STATE or path.is_symlink() or not path.parent.is_dir():
        raise ValueError("use a private dedicated copy-guard state directory")
    db = sqlite3.connect(path.resolve().as_uri()+("?mode=rwc" if write else "?mode=ro"),uri=True,timeout=3)
    if write:
        names = {"capture_plan","capture_events"}
        tables = {x[0] for x in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if tables-names:
            db.close()
            raise ValueError("will not write to a non-capture database")
        db.execute("PRAGMA recursive_triggers=ON")
        db.executescript(SCHEMA + "".join(
            f"CREATE TRIGGER IF NOT EXISTS immutable_{table}_{event} BEFORE {event} ON {table} "
            "BEGIN SELECT RAISE(ABORT,'copy-guard receipts are append-only'); END;\n"
            for table in sorted(names) for event in ("UPDATE","DELETE")
        ))
    return db


def frames(db, hour):
    return {phase:(seen,json.loads(body)) for phase,seen,body in db.execute(
        "SELECT phase,seen_ms,body FROM capture_events WHERE hour=?", (hour,)
    )}


def cycle(db, upstream, *, clock=utc_now, feed=l2, reader=select):
    now = clock()
    current = int(now.timestamp())
    hour = current//HOUR*HOUR
    pin = protocol_digest()
    with db:
        db.execute("INSERT OR IGNORE INTO capture_plan VALUES(1,?,?)", (hour+HOUR,pin))
    start, existing = db.execute("SELECT start,protocol_digest FROM capture_plan").fetchone()
    if existing != pin:
        raise ValueError("collector changed; preserve old receipts and start a new state directory")
    if not start<=hour<start+WINDOW:
        return {"state":"outside_plan","start":start,"end":start+WINDOW}
    captured = frames(db,hour)
    for phase,offset in SLOTS.items():
        at = hour+offset
        if not at<=now.timestamp()<=at+GRACE or phase in captured:
            continue
        if phase=="selection":
            body = reader(upstream,hour,now)
        else:
            chosen_at, selection = captured.get("selection",(None,{}))
            row = selection.get("candidate")
            if row is None or selection.get("basis")=="observed_downstream_rejection":
                return {"state":"no_price_target","phase":phase,"hour":hour}
            if phase=="exit" and "entry" not in captured:
                return {"state":"missing_entry","phase":phase,"hour":hour}
            anchor = captured["entry"][0] if phase=="exit" else chosen_at
            q = quote(feed(row["coin"]), row["coin"], at, clock())
            if q.venue_ms<=anchor:
                raise ValueError("quote predates the selection or the entry commitment")
            body = {"bid":str(q.bid),"ask":str(q.ask),"bid_qty":str(q.bid_qty),"ask_qty":str(q.ask_qty),
                    "venue_ms":q.venue_ms,"observed_ms":q.observed_ms}
        seen = clock()
        if (seen<now or not at<=seen.timestamp()<=at+GRACE
                or phase!="selection" and millis(seen)<body["observed_ms"]):
            raise ValueError("capture expired before commit; no backfill")
        with db:
            db.execute("INSERT OR IGNORE INTO capture_events VALUES(?,?,?,?)",
                       (hour,phase,millis(seen),canonical(body)))
        return {"state":"recorded","phase":phase,"hour":hour}
    return {"state":"not_due_or_already_committed","hour":hour}


def window(db, start, end, now):
    (first,pin), = db.execute("SELECT start,protocol_digest FROM capture_plan").fetchall()
    limit = min(first+WINDOW, int(now.timestamp())//HOUR*HOUR)
    if start%HOUR or end%HOUR or not first<=start<end<=limit:
        raise ValueError("export only completed hourly windows from this collection plan")
    rows, counts = [], Counter()
    for hour in range(start,end,HOUR):
        evidence = frames(db,hour)
        selected_at,selected = evidence.get("selection",(None,{}))
        record = selected.get("candidate")
        if not record:
            counts[selected.get("status","missing_selection")] += 1
            continue
        counts[selected["basis"]] += 1
        record.update(selection_ms=selected_at, capture_basis=selected["basis"])
        for phase in ("entry","exit"):
            if phase in evidence:
                record[phase] = evidence[phase][1]
        if {"entry","exit"}<=record.keys():
            counts["quote_pairs"] += 1
            counts["verified_admission_pairs" if record["unchanged_gates"]=="passed" else "price_only_pairs"] += 1
        rows.append(record)
    tape = {"protocol":PROTOCOL,"family":"copy_guard","slots":rows}
    return tape, {"start":start,"end":end,"collector_sha256":pin,"counts":dict(counts)}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--state-dir",type=Path,required=True)
    sub = p.add_subparsers(dest="action",required=True)
    sub.add_parser("collect").add_argument("--decision-db",type=Path,required=True)
    sub.add_parser("status")
    export = sub.add_parser("export")
    export.add_argument("--start",type=int,required=True)
    export.add_argument("--end",type=int,required=True)
    export.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    path = args.state_dir/STATE
    if args.action=="collect" and (not args.decision_db.is_file() or path.resolve()==args.decision_db.resolve()):
        p.error("use a separate existing decision journal")
    with closing(connect(path,write=args.action=="collect")) as db:
        if args.action=="collect":
            result = cycle(db,args.decision_db)
        elif args.action=="status":
            (start,pin), = db.execute("SELECT start,protocol_digest FROM capture_plan").fetchall()
            end = min(start+WINDOW,int(utc_now().timestamp())//HOUR*HOUR)
            _,result = window(db,start,end,utc_now()) if start<end else (None,{"counts":{}})
            result.update(plan_start=start,plan_end=start+WINDOW, collector_sha256=pin,
                          evidence="model inputs only; no order approval")
        else:
            tape,result = window(db,args.start,args.end,utc_now())
            data = (canonical(tape)+"\n").encode("ascii")
            with args.out.open("xb") as out:
                out.write(data)
            result["tape_sha256"] = sha256(data).hexdigest()
    print(json.dumps(result,allow_nan=False,sort_keys=True))


if __name__ == "__main__":
    main()
