from contextlib import closing
from datetime import UTC, datetime, timedelta
import json
import sqlite3

import pytest

from scripts.publish_dashboard_status import copy_execution_status
from src.discovery.wallet_automation_evidence import (
    COPY_OBSERVATION,
    copy_evidence_group,
    copy_wallet_receipt,
)
from src.learning.copy_execution_review import review

NOW = datetime(2026, 11, 30, 10, tzinfo=UTC)
OPEN = NOW - timedelta(minutes=35)
DETECTED = OPEN - timedelta(seconds=3)
SOURCE = "copy_trade:0x" + "a" * 40


def configured_wallet(**updates):
    return {
        "bot_detector": {
            "method": "adaptive_v1",
            "observed_utc": (NOW - timedelta(days=1)).isoformat(),
            "score": 0.2,
            "confidence": 0.7,
            "threshold": 0.6,
            "flagged": False,
            "observations": 150,
        }
        | updates,
        "sample_is_capped": False,
    }


def test_wallet_receipt_requires_as_of_evidence_and_ignores_legacy_score():
    raw = configured_wallet()
    assert copy_evidence_group(copy_wallet_receipt(raw), DETECTED) == "low_evidence"
    assert (
        copy_evidence_group(
            copy_wallet_receipt(configured_wallet(score=0.55)), DETECTED
        )
        == "automation_signals"
    )
    assert (
        copy_evidence_group(
            copy_wallet_receipt(configured_wallet(flagged=True)), DETECTED
        )
        == "detector_flagged"
    )
    for meta in [
        {"bot_score": 0},
        {"bot_score": 3},
        raw | {"sample_is_capped": True},
        configured_wallet(observed_utc=NOW.isoformat()),
        configured_wallet(observed_utc=(NOW - timedelta(days=9)).isoformat()),
        configured_wallet(confidence=0.3),
        configured_wallet(observations=49),
    ]:
        assert copy_evidence_group(copy_wallet_receipt(meta), DETECTED) == "unverified"


def schema(db):
    db.executescript("""
        CREATE TABLE decision_snapshots(decision_id TEXT, created_at, source_key, side, coin, source,
            firewall_decision, paper_trade_id, final_status, rejection_reason);
        CREATE TABLE decision_stage_events(decision_id, created_at, stage, status, metadata);
        CREATE TABLE paper_trades(id,coin,side,status,opened_at,closed_at,pnl,entry_price,exit_price,
            size,leverage,metadata);
        CREATE TABLE traders(metadata);
        INSERT INTO traders VALUES ('{"bot_score":5}');
    """)


def decision(db, name, trade_id=None, *, created=DETECTED, blocked=False):
    db.execute(
        """
        INSERT INTO decision_snapshots VALUES(?,?,?,'short','BTC','copy_trade',?,?,?,?)
    """,
        (
            name,
            created.isoformat(),
            SOURCE,
            "blocked" if blocked else "approved",
            trade_id,
            "copy_prescreen_rejected" if blocked else "paper_closed",
            "Recent copy_trade trades are underperforming" if blocked else None,
        ),
    )


def event(db, name, *, captured=None, **patch):
    when = captured or OPEN - timedelta(seconds=1)
    body = {
        "observed_utc": DETECTED.isoformat(),
        "wallet": copy_wallet_receipt(configured_wallet()),
        "source_ref": 100,
        "observed_mid": 99,
        "recent_poll": True,
    } | patch
    db.execute(
        "INSERT INTO decision_stage_events VALUES(?,?,?,'observed',?)",
        (name, when.isoformat(), COPY_OBSERVATION, json.dumps(body)),
    )


def trade(db, name, trade_id, **patch):
    meta = {
        "source": "copy_trade",
        "source_key": SOURCE,
        "decision_id": name,
        "close_reason": "take_profit",
        "gross_pnl_before_fees": 1.0,
        "total_fees_paid": 0.1,
        "total_slippage_cost": 0.02,
    } | patch
    db.execute(
        """
        INSERT INTO paper_trades VALUES(?,'BTC','short','closed',?,?,.9,98,97,1,1,?)
    """,
        (
            trade_id,
            OPEN.isoformat(),
            (OPEN + timedelta(minutes=5)).isoformat(),
            json.dumps(meta),
        ),
    )


def test_report_does_not_backfill_outcomes_or_apply_current_wallet_tags(tmp_path):
    path = tmp_path / "paper.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        schema(db)
        for ref, pos in [
            ("verified", 1),
            ("missing-quote", None),
            ("reconciled", 2),
            ("late", 3),
            ("duplicate", 4),
            ("history", 5),
            ("other-join", 6),
        ]:
            decision(db, ref, pos, blocked=pos is None)
        decision(db, "different-decision", 6)
        decision(db, "bad-time")
        decision(db, "old", created=NOW - timedelta(days=10))
        for ref, pos in [
            ("verified", 1),
            ("reconciled", 2),
            ("late", 3),
            ("duplicate", 4),
            ("history", 5),
            ("other-join", 6),
        ]:
            trade(
                db,
                ref,
                pos,
                **({"close_reason": "live_reconciled_closed"} if pos == 2 else {}),
            )
        event(db, "verified")
        event(db, "missing-quote", wallet={}, observed_mid=None, recent_poll=False)
        event(db, "reconciled")
        event(db, "late", captured=OPEN + timedelta(seconds=1))
        event(db, "duplicate")
        event(db, "duplicate")
        event(db, "other-join")
        event(db, "bad-time", observed_utc=NOW.isoformat())

    before = path.read_bytes()
    report = review(path, NOW)
    assert path.read_bytes() == before
    assert report["intake"] == {"attempts": 9, "paper_links": 7, "performance_guard": 1}
    assert report["events"] == 5
    assert report["event_issues"] == {"duplicate": 2, "invalid": 1}
    assert report["paper_approval"] is False and report["live_approval"] is False
    assert SOURCE not in json.dumps(report)
    unknown, low, _, _ = report["groups"]
    assert (
        unknown["attempts"] == 1
        and unknown["source_bps"] is None
        and unknown["net"] is None
    )
    assert low["attempts"] == 4 and low["source_bps"] == pytest.approx(100)
    assert low["paper_bps"] == pytest.approx(10_000 / 99)
    assert low["opened"] == 2 and low["delay_s"] == 3
    assert low["closed"] == 2 and low["verified_closes"] == 1
    assert low["net"] == pytest.approx(0.9 / 98 * 75)
    assert low["stressed_net"] < low["net"]

    summary = tmp_path / "latest.json"
    summary.write_text(json.dumps(report), encoding="ascii")
    assert copy_execution_status(summary, NOW)["stale"] is False
    assert copy_execution_status(summary, NOW + timedelta(minutes=22))["stale"] is True
    summary.write_text(json.dumps({**report, "paper_approval": True}), encoding="ascii")
    assert copy_execution_status(summary, NOW) is None
