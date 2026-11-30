from contextlib import closing
from datetime import UTC, datetime, timedelta
import json
import sqlite3

import pytest

from scripts.run_btc_short_learning import tick
from src.learning.btc_short_challenger import (
    REVIEW_LAG,
    TRIAL_WINDOW,
    forward,
    load_dataset,
    make_decision,
    train,
)

NOW = datetime(2026, 11, 30, 10, tzinfo=UTC)
VERSION = "rules-v2:" + "a" * 24
COHORT = ["30", VERSION]


def test_dataset_requires_linked_prior_decisions_and_reconciled_paper_costs(tmp_path):
    path = tmp_path / "paper.db"
    entry = NOW - timedelta(minutes=30)
    valid = {
        "source": "strategy",
        "strategy_type": "scalping",
        "source_key": "strategy:scalping",
        "strategy_evidence": {
            "source_key": "strategy:scalping",
            "route": "strategy",
            "instance": "30",
            "version": VERSION,
            "build_revision": "b" * 40,
        },
        "gross_pnl_before_fees": 1,
        "total_fees_paid": 0.1,
        "total_slippage_cost": 0.02,
        "close_reason": "take_profit",
    }
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE paper_trades(id,coin,side,status,opened_at,closed_at,pnl,entry_price,
                exit_price,size,leverage,metadata);
            CREATE TABLE decision_snapshots(decision_id, paper_trade_id,created_at,raw_confidence,
                source_key,coin,side,firewall_decision);
        """)
        for n, patch, lag, seconds, coin in [
            (1, {}, 1, 60, "BTC"),
            (2, {"strategy_evidence": None}, 1, 60, "BTC"),
            (3, {}, -1, 60, "BTC"),
            (4, {}, 1, 60, "BTC"),
            (5, {"close_reason": "live_reconciled_closed"}, 1, 60, "BTC"),
            (6, {}, 1, 3600, "BTC"),
            (7, {}, 1, 60, "ETH"),
            (8, {"source": "copy"}, 1, 60, "BTC"),
            (9, {}, 1, 60, "BTC"),
        ]:
            key = f"d{n}"
            db.execute(
                "INSERT INTO paper_trades VALUES(?,?,'short','closed',?,?,.9,100,99,1,1,?)",
                (
                    n,
                    coin,
                    entry.isoformat(),
                    (entry + timedelta(seconds=seconds)).isoformat(),
                    json.dumps({**valid, **patch, "decision_id": key}),
                ),
            )
            at = (entry - timedelta(seconds=lag)).isoformat()
            db.execute(
                "INSERT INTO decision_snapshots VALUES(?,?,?,?, 'strategy:scalping',?,'short',?)",
                (key, n, at, 0.64, coin, "blocked" if n == 9 else "approved"),
            )
            if n == 4:
                db.execute(
                    "INSERT INTO decision_snapshots VALUES('duplicate',4,?,.56,'strategy:scalping','BTC','short','approved')",
                    (at,),
                )
    before = path.read_bytes()
    outcome = load_dataset(path, NOW + timedelta(hours=1))
    assert path.read_bytes() == before
    assert outcome["closed"] == 7
    assert len(outcome["unverified"]) == 3
    assert outcome["exclusions"] == {
        "missing_exact_rule": 1,
        "unverified_entry_inputs": 2,
        "missing_or_reused_decision": 1,
        "unverified_close": 1,
        "funding_coverage_unverified": 1,
    }
    (row,) = outcome["verified"]
    assert row["trade_id"] == 1 and row["cohort"] == COHORT
    assert row["net"] == pytest.approx(0.675)
    assert row["stress"] < row["net"]


def example(n, at, *, status="closed"):
    strong = n % 2 == 0
    return {
        "trade_id": n,
        "decision_id": str(n),
        "cohort": COHORT,
        "opened_utc": at.isoformat(),
        "closed_utc": (at + timedelta(minutes=4)).isoformat(),
        "status": status,
        "confidence": 0.8 if strong else 0.4,
        "stress": 3 if strong else -1,
    }


def dataset(rows=(), *, candidates=None):
    return {
        "verified": rows,
        "latest_cohort": COHORT,
        "closed": len(rows),
        "candidates": rows if candidates is None else candidates,
        "unverified": [],
        "exclusions": {},
    }


def test_training_embargo_and_append_only_forward_receipt():
    historical = [example(n, NOW - timedelta(days=2 + n)) for n in range(36)]
    fresh = example(100, NOW - timedelta(hours=3))
    rows = dataset([*historical, fresh])
    sample, _, pick = train(rows, NOW)
    assert fresh not in sample and pick["threshold"] == 0.5
    assert train(dataset(historical[:29]), NOW)[2] is None
    with closing(sqlite3.connect(":memory:")) as ledger:
        result = tick(ledger, rows, NOW)
        frozen = result["challenge"]
        assert frozen["frozen_utc"] == NOW.isoformat()
        assert not result["paper_approval"] and not result["live_approval"]
        at = NOW + timedelta(minutes=5)
        short = example(101, at, status="open")
        rows = dataset(historical, candidates=[short])
        tick(ledger, rows, at + timedelta(minutes=1))
        (prior,) = ledger.execute("SELECT value FROM receipts").fetchone()
        assert json.loads(prior)["action"] == "skip"
        rows["candidates"] = [{**short, "confidence": 0.9}]
        assert tick(ledger, rows, at + timedelta(minutes=2))["challenge"] == frozen
        assert ledger.execute("SELECT value FROM receipts").fetchone() == (prior,)
        assert (
            make_decision(
                {**frozen, "cohort": COHORT}, short, at + timedelta(minutes=6)
            )
            is None
        )
        assert (
            make_decision(
                {**frozen, "cohort": COHORT}, {**short, "status": "closed"}, at
            )
            is None
        )
        revised = example(101, at) | {"confidence": 0.9}
        evaluated = tick(ledger, dataset([revised]), at + timedelta(minutes=7))
        assert evaluated["forward"]["missing_prior_receipts"] == 1
        assert evaluated["forward"]["challenger_net"] is None


def test_review_defers_until_fixed_deadline_and_counts_unverified_opportunities():
    frozen = {
        "cohort": COHORT,
        "threshold": 0.5,
        "frozen_utc": NOW.isoformat(),
        "policy": "frozen",
    }
    rows = [example(n, NOW + timedelta(days=n + 1)) for n in range(36)]
    receipts = {
        row["trade_id"]: make_decision(
            frozen,
            {**row, "status": "open"},
            datetime.fromisoformat(row["opened_utc"]) + timedelta(minutes=2),
        )
        for row in rows
    }
    evidence = dataset(rows)
    deadline = NOW + TRIAL_WINDOW + REVIEW_LAG
    assert (
        forward(evidence, frozen, receipts, deadline - timedelta(seconds=1))[1]
        == "Collecting forward evidence"
    )
    summary, verdict = forward(evidence, frozen, receipts, deadline)
    assert summary["opportunities"] == 36 and summary["lift"] == 18
    assert verdict == "Ready for human review"
    evidence["unverified"] = [
        {"cohort": COHORT, "opened_utc": (NOW + timedelta(days=n)).isoformat()}
        for n in (40, 41)
    ]
    summary, verdict = forward(evidence, frozen, receipts, deadline)
    assert summary["missing_verified_outcome"] == 2
    assert verdict == "Trial ended; insufficient evidence"
    evidence["latest_cohort"] = None
    assert (
        forward(evidence, frozen, receipts, deadline)[1]
        == "Cohort changed; keep current"
    )
