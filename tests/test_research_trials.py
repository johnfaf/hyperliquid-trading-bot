from datetime import UTC, datetime
from hashlib import sha256
import json
import sqlite3

import pytest

from scripts.record_kronos_shadow import LOOKBACK, commit
from scripts.capture_research_quote import capture
from scripts.run_research_trials import assemble
from src.backtest.candle_exit_replay import BAR_MS
from src.backtest.research_counterfactual import HOUR, PROTOCOL, evaluate
from src.learning import research_trials as ledger

T = 1704153600
MODEL = "d"*64
PARAMS = {"confidence_floor": .65}
PROPOSAL = {"family":"copy_guard","params":PARAMS,"hypothesis":"Verify the skipped entries after costs"}


def quote(hour, offset, p):
    return {"bid":str(p),"ask":str(p+.1),"bid_qty":"100","ask_qty":"100",
            "observed_ms":(hour+offset)*1000+100,"venue_ms":(hour+offset)*1000}


def candidate(hour, *, guard="underperformance_only", gates="passed", exit_price=98):
    return {"hour":hour,"state":"candidate","decision_ms":hour*1000+1000,"coin":"BTC","side":"long",
            "source":"copy_trade","guard":guard,"unchanged_gates":gates,"confidence":.7,
            "entry":quote(hour,900,100),"exit":quote(hour,2400,exit_price)}


def window(tmp,name,start,rows):
    path = tmp/name
    raw = json.dumps({"protocol":PROTOCOL,"family":"copy_guard","slots":rows}).encode()
    path.write_bytes(raw)
    return path, {"start":start,"end":start+2*HOUR,"sha256":sha256(raw).hexdigest()}


def test_copy_guard_prices_only_same_opportunities_and_marks_unknown():
    rows = [candidate(T),candidate(T+HOUR,exit_price=104),
            candidate(T+2*HOUR,gates="unknown",exit_price=150),candidate(T+3*HOUR,guard="allowed")]
    rows[-1]["entry"]["observed_ms"] += 120000
    result = evaluate("copy_guard",PARAMS,T,T+5*HOUR,rows)
    assert result["counts"]["measured"] == 2
    assert result["counts"]["other_gates_unverified"] == result["counts"]["quotes_unmeasured"] == 1
    assert result["counts"]["missing_decision"] == 1
    assert result["scores"]["stress"]["control"]["net"] == 0
    widths = result["guard_impact"]
    assert widths["stress_losses_avoided"] > 0 and widths["stress_winners_missed"] > 0
    assert result["scores"]["stress"]["candidate"]["net"] == pytest.approx(
        widths["stress_winners_missed"] - widths["stress_losses_avoided"])


def test_registry_is_append_only_duplicate_aware_and_pins_evidence(tmp_path):
    db = tmp_path/"paper.research.sqlite3"
    train, tw = window(tmp_path,"train.json",T,[candidate(T)])
    val, vw = window(tmp_path,"val.json",T+2*HOUR,[candidate(T+2*HOUR)])
    receipt = ledger.reserve(db,PROPOSAL,batch="copy-baseline",train=tw,validation=vw)
    duplicate = ledger.reserve(db,{**PROPOSAL,"hypothesis":"A different label only"},batch="another",
                               train=tw,validation=vw)
    assert duplicate == {"id":receipt["id"],"status":"duplicate"}
    with pytest.raises(ValueError,match="SHA-256"):
        ledger.run(db,receipt["id"],train_path=val,validation_path=train)
    out = ledger.run(db,receipt["id"],train_path=train,validation_path=val)
    assert out["state"]=="blocked" and not out["paper_approved"] and not out["live_approved"]
    assert any(r[1]=="unmeasured" for r in out["reasons"])
    with sqlite3.connect(db) as conn, pytest.raises(sqlite3.IntegrityError,match="append-only"):
        conn.execute("UPDATE trial_results SET result='{}'")
    assert ledger.run(db,receipt["id"],train_path=train,validation_path=val)==out
    packet = ledger.proposal_packet(db)
    assert packet["history"][0]["state"]=="blocked"
    assert str(train) not in json.dumps(packet) and tw["sha256"] not in json.dumps(packet)


def test_proposal_rejects_execution_parameters_overlap_and_budget(tmp_path,monkeypatch):
    db=tmp_path/"safe.research.sqlite3"
    _,tw=window(tmp_path,"a.json",T,[candidate(T)])
    _,vw=window(tmp_path,"b.json",T+2*HOUR,[candidate(T+2*HOUR)])
    with pytest.raises(ValueError,match="allowlist"):
        ledger.reserve(db,{**PROPOSAL,"params":{**PARAMS,"max_leverage":20}},
                       batch="copy",train=tw,validation=vw)
    with pytest.raises(ValueError,match="chronological"):
        ledger.reserve(db,PROPOSAL,batch="copy",train=vw,validation=tw)
    monkeypatch.setattr(ledger,"TRIAL_LIMIT",1)
    ledger.record_rejection(db,batch="copy",proposal_digest="b"*64)
    ledger.record_rejection(db,batch="copy",proposal_digest="b"*64)
    with pytest.raises(ValueError,match="budget"):
        ledger.reserve(db,PROPOSAL,batch="copy",train=tw,validation=vw)
    assert len(ledger.recent(db)["rejected_proposals"])==1


def test_forecast_commits_causal_closed_prefix_and_has_its_own_skip_arm():
    obs=T*1000+1500
    history=[{"t":t,"received_ms":t+BAR_MS,"open":100,"high":102,"low":99,"close":101,"volume":1}
             for t in range(T*1000-LOOKBACK*BAR_MS,T*1000,BAR_MS)]
    history[-2]["close"]=100.5
    decision={"hour":T,"decision_ms":obs,"coin":"BTC","side":"long","unchanged_gates":"passed"}
    def pred(rows):
        assert len(rows)==LOOKBACK and rows[-1][0]+BAR_MS<=obs
        return 99
    def clock():
        return datetime.fromtimestamp((obs+1000)/1000,UTC)
    row = commit(history,decision,MODEL,pred,clock=clock)
    row.update(entry=quote(T,900,100),exit=quote(T,2400,98))
    scores = evaluate("kronos_skip",{"forecast_floor_bps":0},T,T+HOUR,[row],forecast_model=MODEL)
    assert scores["scores"]["stress"]["candidate"]["net"] == 0
    assert scores["scores"]["stress"]["control"]["net"] < 0
    assert scores["scores"]["stress"]["simple"]["net"] == scores["scores"]["stress"]["control"]["net"]
    row["forecast_ms"]=(T+900)*1000
    assert evaluate("kronos_skip",{"forecast_floor_bps":0},T,T+HOUR,[row],
                    forecast_model=MODEL)["scores"] is None
    history[-1]["received_ms"]=obs+1
    with pytest.raises(ValueError,match="future candle"):
        commit(history,decision,MODEL,pred,clock=clock)


def test_gate_cannot_approve_when_all_three_arms_are_unmeasured():
    result = evaluate("copy_guard",PARAMS,T,T+HOUR,[])
    gated = ledger.gate("copy_guard",{"train":result,"validation":result})
    assert {reason[1] for reason in gated["reasons"]}=={"unmeasured","insufficient_sample"}
    assert not gated["paper_approved"] and not gated["live_approved"]


def test_forward_stays_locked_until_the_complete_unseen_window():
    at = datetime.fromtimestamp(T,UTC)
    start = T+24*HOUR
    end = start+2*HOUR
    plan = ledger.freeze_forward(PROPOSAL,start,end,clock=lambda:at)
    tape = {"protocol":PROTOCOL,"family":"copy_guard","slots":[candidate(start)]}
    with pytest.raises(ValueError,match="not finished"):
        ledger.score_forward(plan,tape,clock=lambda:at)
    out = ledger.score_forward(plan,tape,clock=lambda:datetime.fromtimestamp(end,UTC))
    assert out["evidence_class"]=="operator_pinned_modeled_forward"
    assert out["results"]["counts"]["measured"]==1


def test_quote_capture_requires_the_original_slot():
    entry = T+900
    row = candidate(T)
    del row["entry"],row["exit"]
    def feed(coin):
        return {"coin":coin,"time":entry*1000,"levels":[[{"px":"100","sz":"2"}],[{"px":"100.1","sz":"2"}]]}
    with pytest.raises(ValueError,match="backfill"):
        capture(row,"entry",clock=lambda:datetime.fromtimestamp(entry+60,UTC),feed=feed)
    fresh = capture(row,"entry",clock=lambda:datetime.fromtimestamp(entry+1,UTC),feed=feed)
    assert fresh["entry"]["venue_ms"]==entry*1000 and "entry" not in row


def test_assembly_preserves_missing_hours_and_rejects_wrong_slot_name(tmp_path):
    (tmp_path/f"{T}.json").write_text(json.dumps(candidate(T)),encoding="ascii")
    raw, count = assemble(tmp_path,"copy_guard",T,T+2*HOUR)
    assert count==1 and json.loads(raw)["slots"][0]["hour"]==T
    (tmp_path/f"{T+HOUR}.json").write_text(json.dumps(candidate(T)),encoding="ascii")
    with pytest.raises(ValueError,match="filename"):
        assemble(tmp_path,"copy_guard",T,T+2*HOUR)
