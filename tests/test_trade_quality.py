from contextlib import closing
from datetime import UTC, datetime, timedelta
from decimal import Decimal
import json
import sqlite3

import config
import pytest

from src.analysis.scalping_audit import audit
from src.data import decision_coverage
from src.trading.live_trader_helpers import make_cloid
from src.trading.order_journal import Fill, OrderJournal
from src.trading.stock_evidence import StockEvidence, read_summary
from src.ui.v2.trade_quality import quality

NOW = datetime(2026, 11, 30, 12, tzinfo=UTC)


def create_ledger(path):
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE paper_trades (id INTEGER PRIMARY KEY, coin TEXT, side TEXT, status TEXT,
                opened_at TEXT, closed_at TEXT, pnl REAL, entry_price REAL, exit_price REAL,
                size REAL, leverage REAL, metadata TEXT);
            CREATE TABLE decision_snapshots (decision_id TEXT PRIMARY KEY, created_at TEXT,
               updated_at TEXT, coin TEXT, source TEXT, source_key TEXT, strategy_type TEXT,
               final_status TEXT, paper_trade_id INTEGER);
        """)


def insert_trade(db, no, close, exit_price, source="strategy", **extra):
    gross = (100-exit_price)*2
    db.execute("INSERT INTO paper_trades VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (
        no, "BTC", "short", "closed", (close-timedelta(minutes=5)).isoformat(), close.isoformat(),
        gross-1, 100., exit_price, 1., 2.,
        json.dumps({"source": source, "strategy_type": "scalping", "close_reason": "time_limit",
                    "gross_pnl_before_fees": gross, "total_fees_paid": 1., "total_slippage_cost": .1,
                    "funding_accrued": 0., **extra}),
    ))


def test_audit_stresses_once_and_keeps_routes_and_unknowns_separate(tmp_path):
    path = tmp_path/"bot.db"
    create_ledger(path)
    day = NOW - timedelta(days=1, minutes=20)
    with closing(sqlite3.connect(path)) as db, db:
        insert_trade(db, 1, day, 95)
        insert_trade(db, 2, day+timedelta(minutes=5), 98)
        insert_trade(db, 3, day-timedelta(days=1), 104)
        insert_trade(db, 4, day, 94, "arena_champion", funding_coverage={"state": "incomplete"})
        insert_trade(db, 5, day, 200, synthetic_reconciliation=True)
        insert_trade(db, 6, NOW, 15)
        for decision, status, linked in (
            ("open", "paper_closed", 1), ("rejected", "risk_rejected", None),
            ("failed", "paper_open_failed", None), ("missing_link", "paper_opened", 999),
        ):
            at = (day-timedelta(minutes=15)).isoformat()
            db.execute("INSERT INTO decision_snapshots VALUES (?,?,?,?,?,?,?,?,?)",
                       (decision, at, at, "BTC", "strategy", "strategy:scalping", "scalping", status, linked))
    report = audit(path, now=NOW)
    direct = next(row for row in report["cohorts"] if row["route"] == "Direct strategy")
    arena = next(row for row in report["cohorts"] if row["route"] == "Arena champion")
    assert direct["net"] == {"n": 3, "days": 2, "net": 3, "without_best": -6, "without_best_day": -9}
    assert direct["stress"]["net"] == pytest.approx(3 - (195+198+204)*2*.0008)
    assert direct["verified_stress"]["n"] == 3
    assert direct["excluded"] == {"reconciliation_or_tainted": 1}
    assert direct["costs"]["total_fees_paid"] == {"n": 3, "sum": 3.}
    assert arena["net"]["n"] == 1 and arena["verified_stress"]["n"] == 0
    assert report["candidates"]["Direct strategy"] == {
        "total": 4, "linked_paper_open": 1, "rejected": 1, "paper_execution_failed": 1, "unresolved": 1,
    }
    assert audit(tmp_path/"missing.db", now=NOW)["candidates"] is None
    assert not (tmp_path/"missing.db").exists()


def test_activity_uses_exact_no_signal_quotes_and_order_evidence(tmp_path, monkeypatch):
    from src.core import clock_provider

    ledger = tmp_path/"bot.db"
    create_ledger(ledger)
    monkeypatch.setattr(config, "DB_PATH", str(ledger))
    monkeypatch.setattr(clock_provider, "utc_now", lambda: NOW-timedelta(minutes=3))
    monkeypatch.setenv("DECISION_COVERAGE_ENABLED", "true")
    with decision_coverage.track_cycle(1):
        decision_coverage.expect("arena", [])
        refs = decision_coverage.expect("strategy", [{"coin": "BTC"}]*5)
        decision_coverage.resolve(refs[0], "no_signal")
        decision_coverage.resolve(refs[1], "blocked", reason="quote_unavailable")
        decision_coverage.resolve(refs[2], "blocked", context={"stage": "paper_admission"})
        decision_coverage.resolve(refs[4], "decision_linked", reason="copy:signal rationale", decision="reject-copy")
    with decision_coverage.track_cycle(2):
        decision_coverage.expect("strategy", [])
        decision_coverage.mark_failed()
    journal = OrderJournal(ledger.with_suffix(".orders.sqlite3"), "hyperliquid:sample:account")
    for marker, status in (("unfilled", "canceled"), ("partial", "canceled"), ("pending", "accepted")):
        stamp = (NOW-timedelta(minutes=4)).isoformat()
        with closing(sqlite3.connect(ledger)) as db, db:
            db.execute("INSERT INTO decision_snapshots VALUES (?,?,?,?,?,?,?,?,?)",
                       (marker, stamp, stamp, "BTC", "strategy", "strategy:scalping", "scalping", "candidate", None))
        ref = make_cloid("entry", marker)
        assert journal.reserve(ref, {"symbol": "BTC"}, entry=True)
        journal.observe(ref, status, marker)
        if marker == "partial":
            journal.record_fills([Fill("partial-fill", marker, "BTC", "buy", Decimal("0.1"), Decimal("100"), stamp)])
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("ALTER TABLE decision_snapshots ADD COLUMN rejection_reason TEXT")
        db.execute("INSERT INTO decision_snapshots VALUES (?,?,?,?,?,?,?,?,?,?)",
                   ("reject-copy", stamp, stamp, "BTC", "copy_trade", "copy_trade", None,
                    "copy_prescreen_rejected", None, "copy candidate cap (2/2)"))
    result = quality(ledger, now=NOW)
    assert result["crypto"]["activity"] == {
        "no_signal": 1, "risk_blocked": 1, "quote_unusable": 1, "unresolved": 1, "empty_scans": 1, "other_blocked": 1,
    }
    assert dict(result["crypto"]["activity_blockers"]) == {
        "quote_unavailable": 1, "risk_blocked": 1, "copy_candidate_cap": 1,
    }
    assert result["crypto_orders"] == {"linked": 3, "terminal_without_recorded_fill": 1}
    assert result["closes"] == 0
    assert result["stock"] is None


def test_stock_activity_does_not_call_closed_market_no_signal(tmp_path, monkeypatch):
    from src.core import clock_provider

    monkeypatch.setattr(clock_provider, "utc_now", lambda: NOW)
    path, scope = tmp_path/"stock.db", "alpaca-paper:test"
    journal = OrderJournal(path, scope)
    evidence = StockEvidence(path, scope)
    for number, state in enumerate((
        "outside_entry_or_exit_window", "no_order", "quote_not_usable", "daily_limit_reached",
        "order_pending", "order_rejected", "order_rejected", "shadow_intent",
    )):
        stamp = NOW-timedelta(minutes=20-number)
        result = {"state": state}
        if state == "order_rejected":
            ref = f"ref{number}"
            intent = {"client_order_id": ref, "qty": "1", "side": "buy", "symbol": "SPY", "_purpose": "strategy"}
            assert journal.reserve(ref, intent, entry=True)
            journal.observe(ref, "rejected", ref)
            result["intent"] = intent
            if number == 6:
                journal.record_fills([Fill("partial-fill", ref, "SPY", "buy", Decimal("0.1"), Decimal("100"), stamp.isoformat())])
        evidence.record(str(number), result, symbol="SPY", mode="shadow" if number == 7 else "paper",
                        purpose="strategy", observed_at=stamp)
    report = read_summary(path)["activity"]
    assert report["counts"] == {"outside_window": 1, "no_signal": 1, "quote_unusable": 1, "risk_blocked": 1,
                                "order_pending": 1, "order_path": 2, "shadow_intent": 1}
    assert report["terminal_without_recorded_fill"] == 1
