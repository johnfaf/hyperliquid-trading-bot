from contextlib import closing
from datetime import UTC, datetime, timedelta
import json

import pytest

from scripts.collect_copy_guard_evidence import STATE, connect
from scripts.report_copy_risk_replay import build, publish
from src.backtest.copy_risk_replay import code_digest, compare, replay_guard
from src.ui.v2.copy_risk_progress import read_progress

T = 1704153600
DECISION = (T+5)*1000
CAPTURE = (T+6)*1000
SELECTED = (T+610)*1000
REF = "a"*64


def receipt(**updates):
    return {
        "code":code_digest(),"paper_only":True,"status":"blocked",
        "metrics":{"count":40,"avg_return":-.012,"error":.003},
        "settings":{"judge_after":30,"losing_t":2.},
        "signal":{"coin":"BTC","side":"long","price":100.,"confidence":.7,"source_gate":"clear"},
        "single_signal":True,"rotation_enabled":False,
        "book":{"total":1,"coin_count":1,"opposite_count":0,"same_copy":False,"copy_count":0,"copy_cap":5},
        **updates,
    }


def candidate(**updates):
    return {"state":"candidate","hour":T,"decision_ms":DECISION,"selection_ms":SELECTED,
            "coin":"BTC","side":"long","guard":"underperformance_only","source":"copy_trade",
            "confidence":.7,"unchanged_gates":"unknown","decision_ref":REF,**updates}


def test_replay_matches_exact_guard_and_leaves_unknown_downstream_inputs_unmeasured():
    packet = receipt()
    assert replay_guard(packet)=="blocked"
    basis,row = compare(candidate(),(CAPTURE,packet))
    assert basis=="off_dynamic_gates_unmeasured" and row["unchanged_gates"]=="unknown"
    # Only losses that are clear, and only over enough trades, stop copying.
    assert replay_guard(receipt(metrics={**packet["metrics"],"error":.007}))=="healthy"
    assert replay_guard(receipt(metrics={**packet["metrics"],"count":29}))=="insufficient"
    packet["metrics"]["error"] = None
    assert compare(candidate(),(CAPTURE,packet))[0]=="invalid_capture"


@pytest.mark.parametrize(("updates","state"),[
    ({}, "off_still_blocked"),
    ({"rotation_enabled":True}, "off_dynamic_gates_unmeasured"),
    ({"single_signal":False}, "off_dynamic_gates_unmeasured"),
])
def test_book_rejection_requires_stable_single_signal_book(updates,state):
    packet = receipt(**updates)
    packet["book"]["opposite_count"] = 1
    assert compare(candidate(),(CAPTURE,packet))[0]==state


def test_late_or_wrong_capture_and_guard_disagreement_cannot_promote():
    for observed,packet,expected in (
        (SELECTED+1,receipt(),"unbound_capture"),
        (CAPTURE,receipt(code="b"*64),"unbound_capture"),
        (CAPTURE,receipt(status="healthy"),"guard_disagreement"),
        (CAPTURE,receipt(paper_only=False),"unbound_capture"),
    ):
        status,row = compare(candidate(unchanged_gates="passed"),(observed,packet))
        assert status==expected and row["unchanged_gates"]=="unknown"


def test_existing_verified_paper_admission_is_shared_not_a_new_approval():
    packet = receipt(status="insufficient",metrics={"count":1,"avg_return":-.01,"error":0.})
    status,row = compare(candidate(guard="allowed",unchanged_gates="passed"),(CAPTURE,packet))
    assert status=="verified_unchanged_admission" and row["unchanged_gates"]=="passed"
    packet["signal"]["source_gate"] = "source_blocklist"
    assert compare(row,(CAPTURE,packet))[0]=="admission_disagreement"


def test_publisher_uses_v1_tape_and_never_turns_price_only_evidence_into_pnl(tmp_path):
    with closing(connect(tmp_path/STATE,write=True)) as db, db:
        db.execute("INSERT INTO capture_plan VALUES(1,?,?)",(T,"d"*64))
        source = candidate()
        del source["selection_ms"]
        selection = {"status":"selected","basis":"downstream_not_run","candidate":source}
        db.execute("INSERT INTO capture_events VALUES(?,?,?,?)",(T,"selection",SELECTED,json.dumps(selection)))
        for phase,offset,price in (("entry",900,100),("exit",2400,115)):
            seen = (T+offset)*1000+100
            q = {"bid":price,"ask":price+.1,"bid_qty":10,"ask_qty":10,"observed_ms":seen,"venue_ms":seen-100}
            db.execute("INSERT INTO capture_events VALUES(?,?,?,?)",(T,phase,seen,json.dumps(q)))
    now = datetime.fromtimestamp(T+3601,UTC)

    def source_reader(path,start,end,refs):
        assert (start,end,refs)==(T,T+3600,{REF})
        return {REF:(CAPTURE,receipt())}

    status,tape,diag = build(tmp_path,tmp_path/"not-opened.db",now,capture_reader=source_reader)
    assert status["quote_pairs"]==status["unmeasured"]==1 and status["guard_impact"] is None
    assert status["verified_admissions"]==0 and not status["live_approved"]
    assert diag["parity"]=={"off_dynamic_gates_unmeasured":1}
    assert tape["slots"][0]["unchanged_gates"]=="unknown"
    target = tmp_path/"progress.json"
    publish(target,status)
    assert read_progress(now,path=target)["unmeasured"]==1
    assert read_progress(now+timedelta(minutes=16),path=target)=={}


def test_paper_copy_hook_records_only_bounded_inputs_and_cannot_submit(monkeypatch):
    from src.trading import copy_trader

    trader = copy_trader.CopyTrader()
    monkeypatch.setenv("BOT_RUN_MODE","paper")
    monkeypatch.setattr(copy_trader.config,"LIVE_TRADING_ENABLED",False)
    monkeypatch.setattr(copy_trader.config,"LIGHTER_LIVE_TRADING_ENABLED",False)
    monkeypatch.setattr(copy_trader.clock_provider,"utc_now",lambda:datetime.fromtimestamp(T+10,UTC))
    seen = []
    monkeypatch.setattr(copy_trader.decision_journal,"record_stage_event",lambda *a,**kw:seen.append(kw))
    monkeypatch.setattr(copy_trader.db,"open_paper_trade",lambda **_:pytest.fail("observer submitted an order"))
    address = "0x"+"1"*40
    raw = {"type":"copy_open","source_trader":address,"decision_id":"local-id","price":100.,
           "copy_observation":{"recent_poll":True,"wallet":address}}
    signal = copy_trader.signal_from_copy_trade(address,"BTC","long",100.,confidence=.7)
    packet = receipt()
    guard = {"status":packet["status"],"metrics":packet["metrics"]}
    for _ in range(26):
        trader._capture_research_inputs(raw,signal,guard,{"balance":1000},[],[],{},True)
    assert len(seen)==24
    encoded = json.dumps(seen[0])
    assert address not in encoded and seen[0]["metadata"]["paper_only"] is True
    trader._risk_snapshot_count = 0
    monkeypatch.setattr(copy_trader.config,"LIVE_TRADING_ENABLED",True)
    trader._capture_research_inputs(raw,signal,guard,{"balance":1000},[],[],{},True)
    assert len(seen)==24
