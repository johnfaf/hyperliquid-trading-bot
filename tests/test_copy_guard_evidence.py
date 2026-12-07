from contextlib import closing
from datetime import UTC, datetime
import json
import sqlite3

import pytest

from scripts import collect_copy_guard_evidence as collector
from src.backtest.research_counterfactual import evaluate
from src.discovery.wallet_automation_evidence import COPY_OBSERVATION

HOUR = 3600
T = 1704153600
GUARD = "Recent copy_trade trades are underperforming (42 trades)"


def instant(seconds):
    return datetime.fromtimestamp(seconds,UTC)


@pytest.fixture
def journal(tmp_path):
    path = tmp_path/"bot.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE decision_snapshots(decision_id TEXT PRIMARY KEY,source TEXT,coin TEXT,side TEXT,
                raw_confidence REAL,created_at TEXT,updated_at TEXT,final_status TEXT,rejection_reason TEXT,
                live_order_id TEXT,paper_trade_id INTEGER,firewall_decision TEXT);
            CREATE TABLE decision_stage_events(event_id TEXT PRIMARY KEY,decision_id TEXT,created_at TEXT,
                stage TEXT,status TEXT,reason TEXT,metadata TEXT);
            CREATE TABLE paper_trades(id INTEGER PRIMARY KEY,coin TEXT,side TEXT,opened_at TEXT,metadata TEXT);
        """)
    return path


def seed(path, ref, *, hour=T, offset=15, fresh=True, status="copy_prescreen_rejected", reason=GUARD,
         stage="copy_prescreen", terminal_offset=4, approved_trade=False, wrong_link=False, live_ref=None):
    t = hour+offset
    trade_id = offset if approved_trade else None
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("INSERT INTO decision_snapshots VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",(
            ref,"copy_trade","BTC","long",.72,collector.iso(t),collector.iso(t+terminal_offset),status,reason,
            live_ref,trade_id,"approved" if approved_trade else None
        ))
        db.execute("INSERT INTO decision_stage_events VALUES(?,?,?,?,?,?,?)",(
            ref+"-seen",ref,collector.iso(t+1),COPY_OBSERVATION,"observed",None,
            json.dumps({"observed_utc":collector.iso(t-1),"recent_poll":fresh,"wallet":"not exported"})
        ))
        db.execute("INSERT INTO decision_stage_events VALUES(?,?,?,?,?,?,?)",(
            ref+"-terminal",ref,collector.iso(t+terminal_offset),stage,status,reason,json.dumps({"paper_trade_id":trade_id})
        ))
        if approved_trade:
            db.execute("INSERT INTO paper_trades VALUES(?,?,?,?,?)",(
                trade_id,"BTC","long",collector.iso(t+2),
                json.dumps({"source":"copy_trade","decision_id":"wrong" if wrong_link else ref,"pnl":5000})
            ))


def test_select_uses_earliest_fresh_candidate_not_outcome_and_never_leaks_ids(journal):
    seed(journal,"stale",offset=1,fresh=False)
    seed(journal,"first-0x111",offset=7)
    seed(journal,"later-winner",offset=13,stage="paper_execution",status="paper_opened",
         reason="paper_trade_opened",approved_trade=True)
    before = journal.read_bytes()
    found = collector.select(journal,T,instant(T+625))
    assert found["basis"]=="downstream_not_run"
    assert found["candidate"]["decision_ms"]==(T+7)*1000
    assert found["candidate"]["guard"]=="underperformance_only"
    assert found["candidate"]["unchanged_gates"]=="unknown"
    assert "first-0x111" not in json.dumps(found) and "wallet" not in json.dumps(found)
    assert journal.read_bytes()==before


@pytest.mark.parametrize(("changes","expected"),[
    ({}, "verified_paper_admission"),
    ({"wrong_link":True}, "terminal_state_unverified"),
    ({"live_ref":"live-id"}, "terminal_state_unverified"),
    ({"terminal_offset":650}, "terminal_state_unverified"),
])
def test_verified_admission_requires_timely_open_event_and_exact_matching_paper_trade(journal,changes,expected):
    seed(journal,"approved",stage="paper_execution",status="paper_opened",reason="paper_trade_opened",
         approved_trade=True,**changes)
    chosen = collector.select(journal,T,instant(T+610))
    assert chosen["basis"]==expected
    assert (chosen["candidate"]["unchanged_gates"]=="passed")== (expected=="verified_paper_admission")
    assert set(chosen["candidate"])=={
        "hour","state","decision_ms","coin","side","source","confidence","guard","unchanged_gates","decision_ref",
    }


def test_duplicate_paper_link_fails_closed(journal):
    seed(journal,"approved",stage="paper_execution",status="paper_opened",reason="paper_trade_opened",
         approved_trade=True)
    seed(journal,"also-linked",offset=240)
    with closing(sqlite3.connect(journal)) as db, db:
        db.execute("UPDATE decision_snapshots SET paper_trade_id=15 WHERE decision_id='also-linked'")
    chosen = collector.select(journal,T,instant(T+610))
    assert chosen["basis"]=="ambiguous_paper_link"
    assert chosen["candidate"]["unchanged_gates"]=="unknown"


def test_funnel_records_actual_other_rejections_and_does_not_certify_no_signal(journal):
    assert collector.select(journal,T,instant(T+610))=={"status":"no_verifiable_observation"}
    seed(journal,"other",stage="rotation",status="rotation_rejected",reason="position-limit")
    row = collector.select(journal,T,instant(T+610))
    assert row["basis"]=="observed_downstream_rejection"
    assert row["candidate"]["unchanged_gates"]=="blocked"


def test_guard_blocked_quote_pairs_are_prospective_but_not_pnl(journal,tmp_path):
    seed(journal,"blocked",hour=T+HOUR)
    now = T

    def clock():
        return instant(now)

    calls = []

    def feed(coin):
        calls.append(coin)
        return {"coin":coin,"time":now*1000,"levels":[[{"px":"100","sz":"10"}],[{"px":"100.1","sz":"10"}]]}

    with closing(collector.connect(tmp_path/collector.STATE,write=True)) as db:
        assert collector.cycle(db,journal,clock=clock,feed=feed)["start"]==T+HOUR
        now = T+HOUR+610
        assert collector.cycle(db,journal,clock=clock,feed=feed)["phase"]=="selection"
        now = T+HOUR+915
        assert collector.cycle(db,journal,clock=clock,feed=feed)["phase"]=="entry"
        assert collector.cycle(db,journal,clock=clock,feed=feed)["state"]=="not_due_or_already_committed"
        now = T+HOUR+2415
        assert collector.cycle(db,journal,clock=clock,feed=feed)["phase"]=="exit"
        assert calls==["BTC","BTC"]
        with pytest.raises(ValueError,match="completed"):
            collector.window(db,T+HOUR,T+2*HOUR,clock())
        now = T+3*HOUR
        tape,status = collector.window(db,T+HOUR,T+3*HOUR,clock())
        assert status["counts"]=={"downstream_not_run":1,"quote_pairs":1,"price_only_pairs":1,"missing_selection":1}
        assert tape["slots"][0]["selection_ms"]==(T+HOUR+610)*1000
        result = evaluate("copy_guard",{"confidence_floor":.65},T+HOUR,T+3*HOUR,tape["slots"])
        assert result["scores"] is None
        assert result["counts"]=={"other_gates_unverified":1,"missing_decision":1}
        with pytest.raises(sqlite3.IntegrityError,match="append-only"):
            db.execute("DELETE FROM capture_events")


def test_late_selection_and_skipped_entry_can_never_be_backfilled(journal,tmp_path):
    seed(journal,"missed",hour=T+HOUR)
    now = T

    def clock():
        return instant(now)

    def no_quote(_):
        pytest.fail("no public quote should be fetched in these incomplete slots")

    with closing(collector.connect(tmp_path/collector.STATE,write=True)) as db:
        collector.cycle(db,journal,clock=clock,feed=no_quote)
        now = T+HOUR+collector.SELECTION+collector.GRACE+1
        assert collector.cycle(db,journal,clock=clock,feed=no_quote)["state"]=="not_due_or_already_committed"
        now = T+HOUR+collector.ENTRY+15
        assert collector.cycle(db,journal,clock=clock,feed=no_quote)["state"]=="no_price_target"
        now = T+2*HOUR+collector.SELECTION+15
        seed(journal,"on-time",hour=T+2*HOUR)
        collector.cycle(db,journal,clock=clock,feed=no_quote)
        now = T+2*HOUR+collector.EXIT+15
        assert collector.cycle(db,journal,clock=clock,feed=no_quote)["state"]=="missing_entry"


def test_unchanged_collection_protocol_is_required(journal,tmp_path,monkeypatch):
    with closing(collector.connect(tmp_path/collector.STATE,write=True)) as db:
        collector.cycle(db,journal,clock=lambda:instant(T))
        monkeypatch.setattr(collector,"protocol_digest",lambda:"a"*64)
        with pytest.raises(ValueError,match="collector changed"):
            collector.cycle(db,journal,clock=lambda:instant(T+HOUR+610))
