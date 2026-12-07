#!/usr/bin/env python3
"""Publish a bounded copy-risk parity report from two read-only evidence stores."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.collect_copy_guard_evidence import STATE, WINDOW, connect, window
from src.backtest.copy_risk_replay import STAGE, UNREPLAYED, compare
from src.backtest.research_counterfactual import HOUR, PROTOCOL, evaluate
from src.data.decision_coverage import open_readonly
from src.discovery.wallet_automation_evidence import aware_time
from src.learning.research_trials import canonical

FILENAME = "copy_guard_research.json"
PUBLIC_PROTOCOL = "copy-risk-progress-v1"
MAX_CAPTURES = 20_000


def captures(path, start, end, refs):
    if not refs:
        return {}
    a,b = (datetime.fromtimestamp(x,UTC).isoformat() for x in (start,end))
    found = {}
    with closing(open_readonly(path)) as db:
        db.execute("PRAGMA query_only=ON")
        rows = db.execute("""
            SELECT decision_id, created_at, substr(metadata,1,8193) AS metadata
            FROM decision_stage_events WHERE stage=? AND status='captured'
              AND created_at>=? AND created_at<? ORDER BY created_at,event_id LIMIT ?
        """,(STAGE,a,b,MAX_CAPTURES+1)).fetchall()
    if len(rows)>MAX_CAPTURES:
        raise ValueError("risk snapshot extraction exceeded its fixed budget")
    for row in rows:
        ref = row["decision_id"]
        if not isinstance(ref,str) or not 0<len(ref)<=256:
            continue
        key = sha256(ref.encode()).hexdigest()
        if key not in refs:
            continue
        stamp = aware_time(row["created_at"])
        raw = row["metadata"] or ""
        if key in found or stamp is None or len(raw)>8192:
            found[key] = (None,None)
            continue
        try:
            found[key] = (int(stamp.timestamp()*1000),json.loads(raw))
        except (TypeError,ValueError):
            found[key] = (None,None)
    return found


def build(state, paper, now, *, capture_reader=captures):
    with closing(connect(state/STATE)) as db:
        (start,), = db.execute("SELECT start FROM capture_plan").fetchall()
        end = min(start+WINDOW,int(now.timestamp())//HOUR*HOUR)
        if end>start:
            tape, original = window(db,start,end,now)
        else:
            end = start
            tape, original = {"protocol":PROTOCOL,"family":"copy_guard","slots":[]}, {"counts":{}}
    source = tape["slots"]
    receipts = capture_reader(paper,start,end,{r["decision_ref"] for r in source})
    parity = Counter()
    guarded = []
    for row in source:
        diagnosis, verified = compare(row,receipts.get(row["decision_ref"]))
        parity[diagnosis] += 1
        guarded.append(verified)
    tape["slots"] = guarded
    # Both arms use this one tape. A toggle cannot change quotes, sizing or costs.
    score = evaluate("copy_guard",{"confidence_floor":.65},start,end,guarded) if end>start else None
    measured = score["counts"].get("measured",0) if score else 0
    hours = (end-start)//HOUR
    differences = score["counts"].get("differing_opportunities",0) if score else 0
    status = {
        "protocol":PUBLIC_PROTOCOL,"observed_at":now.isoformat(),"plan_start":start,"through":end,
        "completed_hours":hours,"candidates":len(source),"quote_pairs":original["counts"].get("quote_pairs",0),
        "verified_admissions":parity["verified_unchanged_admission"],"off_still_blocked":parity["off_still_blocked"],
        "guard_disagreements":parity["guard_disagreement"]+parity["admission_disagreement"],
        "unmeasured":hours-measured,"measured":measured,"differing_opportunities":differences,
        "guard_impact":score["guard_impact"] if differences else None,"paper_approved":False,"live_approved":False,
    }
    return status, tape, {"parity":dict(parity),"collection":original["counts"],"unreplayed":UNREPLAYED}


def publish(path, status):
    temp = None
    try:
        with NamedTemporaryFile(mode="w",dir=path.parent,encoding="ascii",delete=False) as stream:
            temp = Path(stream.name)
            stream.write(canonical(status)+"\n")
            stream.flush()
            os.fsync(stream.fileno())
        temp.chmod(0o644)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--state-dir",type=Path,required=True)
    p.add_argument("--paper-db",type=Path,required=True)
    p.add_argument("--publish-dir",type=Path)
    p.add_argument("--export-tape",type=Path)
    args = p.parse_args()
    status,tape,diagnostics = build(args.state_dir,args.paper_db,datetime.now(UTC))
    if args.publish_dir:
        publish(args.publish_dir/FILENAME,status)
    result = {**status,**diagnostics}
    if args.export_tape:
        if not status["completed_hours"]:
            p.error("no completed evidence window to export")
        data = (canonical(tape)+"\n").encode("ascii")
        with args.export_tape.open("xb") as out:
            out.write(data)
        result["tape_sha256"] = sha256(data).hexdigest()
    print(canonical(result))


if __name__=="__main__":
    main()
