#!/usr/bin/env python3
"""Publish verified paper examples and score a prospectively locked veto policy."""

import argparse
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.decision_coverage import open_readonly
from src.discovery.wallet_automation_evidence import automation_label
from src.learning.btc_short_challenger import (
    MIN_DAYS,
    MIN_TRADES,
    PROTOCOL,
    REFERENCE_RISK,
    forward,
    load_dataset,
    make_decision,
    train,
)
from src.trading.paper_reporting import fields

VERSION_FILES = (
    "scripts/run_btc_short_learning.py",
    "src/learning/btc_short_challenger.py",
    "src/learning/strategy_evidence.py",
    "src/data/decision_coverage.py",
    "src/signals/source_key.py",
    "src/trading/copy_shadow_report.py",
    "src/trading/paper_funding.py",
    "src/trading/paper_reporting.py",
    "src/trading/trade_decision_memory.py",
)


def encoded(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return sha256(encoded(obj).encode()).hexdigest()


def publish(path, obj):
    with NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete=False
    ) as out:
        out.write(encoded(obj) + "\n")
        temporary = Path(out.name)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def wallet_review(path):
    with closing(open_readonly(Path(path))) as db:
        rows = db.execute(
            "SELECT metadata FROM traders WHERE active=1 LIMIT 10001"
        ).fetchall()
    if len(rows) > 10000:
        return {"available": False, "reason": "read_limit"}
    counts = Counter()
    for row in rows:
        meta = fields(row["metadata"])
        label = automation_label(meta)
        counts[label["bot_tone"]] += 1
        counts["capped"] += int(meta.get("sample_is_capped") is True)
        counts["without_adaptive_score"] += int(label["automation_score"] is None)
    return {
        "available": True,
        "active": len(rows),
        "coverage": dict(counts),
        "copy_eligibility_changed": False,
    }


def initialize(db):
    db.execute("PRAGMA synchronous=FULL")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS study(id INTEGER PRIMARY KEY CHECK (id=1), value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS proposal(id INTEGER PRIMARY KEY CHECK (id=1), value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS review(id INTEGER PRIMARY KEY CHECK (id=1), value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS receipts(trade_id INTEGER PRIMARY KEY, value TEXT NOT NULL);
    """)
    fingerprint = digest(
        {file: sha256((ROOT / file).read_bytes()).hexdigest() for file in VERSION_FILES}
    )
    definition = encoded({"protocol": PROTOCOL, "source_sha256": fingerprint})
    with db:
        db.execute("INSERT OR IGNORE INTO study VALUES(1,?)", (definition,))
        if db.execute("SELECT value FROM study WHERE id=1").fetchone()[0] != definition:
            raise ValueError("frozen learning ledger belongs to a different source")
    return fingerprint


def tick(db, dataset, now):
    source = initialize(db)
    window, options, pick = train(dataset, now)
    row = db.execute("SELECT value FROM proposal WHERE id=1").fetchone()
    if row is None and pick is not None:
        candidate = {
            "cohort": dataset["latest_cohort"],
            "threshold": pick["threshold"],
            "frozen_utc": now.isoformat(),
            "training_digest": digest(window),
            "source_sha256": source,
        }
        candidate["policy"] = digest(candidate)
        with db:
            db.execute(
                "INSERT OR IGNORE INTO proposal VALUES(1,?)",
                (
                    encoded(
                        {
                            **candidate,
                            "training_examples": window,
                            "candidate_comparison": options,
                        }
                    ),
                ),
            )
        row = db.execute("SELECT value FROM proposal WHERE id=1").fetchone()
    verdict, forward_summary = ("Insufficient verified training evidence", None)
    challenge = json.loads(row[0]) if row else None
    if challenge:
        if dataset["latest_cohort"] == challenge["cohort"]:
            for item in dataset["candidates"]:
                receipt = make_decision(challenge, item, now)
                if receipt:
                    with db:
                        db.execute(
                            "INSERT OR IGNORE INTO receipts VALUES(?,?)",
                            (receipt["trade_id"], encoded(receipt)),
                        )
        receipts = {
            trade_id: json.loads(value)
            for trade_id, value in db.execute("SELECT trade_id,value FROM receipts")
        }
        review = db.execute("SELECT value FROM review WHERE id=1").fetchone()
        if not review:
            forward_summary, verdict = forward(dataset, challenge, receipts, now)
            if now.isoformat() >= forward_summary["review_utc"]:
                with db:
                    db.execute(
                        "INSERT OR IGNORE INTO review VALUES(1,?)",
                        (encoded({"metrics": forward_summary, "verdict": verdict}),),
                    )
                review = db.execute("SELECT value FROM review WHERE id=1").fetchone()
        if review:
            result = json.loads(review[0])
            forward_summary, verdict = result["metrics"], result["verdict"]
            if dataset["latest_cohort"] != challenge["cohort"]:
                verdict = "Cohort changed; keep current"
    elif (
        len(window) >= MIN_TRADES
        and len({r["closed_utc"][:10] for r in window}) >= MIN_DAYS
    ):
        verdict = "No training candidate passed; keep current"
    return {
        "protocol": PROTOCOL,
        "source_sha256": source,
        "reported_utc": now.isoformat(),
        "verdict": verdict,
        "closed": dataset["closed"],
        "verified": len(dataset["verified"]),
        "training_ready_rows": len(window),
        "minimum_training_rows": MIN_TRADES,
        "exclusions": dataset["exclusions"],
        "reference_notional": REFERENCE_RISK,
        "challenge": {
            k: challenge[k]
            for k in ("policy", "threshold", "frozen_utc", "training_digest")
        }
        if challenge
        else None,
        "forward": forward_summary,
        "paper_approval": False,
        "live_approval": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-db", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    args = parser.parse_args()
    dataset = load_dataset(args.paper_db, datetime.now(UTC))
    observed = datetime.now(UTC)
    with closing(sqlite3.connect(args.state_dir / "trial.sqlite3", timeout=5)) as state:
        result = tick(state, dataset, observed)
    private = {
        "origin": "reconciled_paper_only",
        "scope": "direct BTC shorts",
        "examples": dataset["verified"],
    }
    result["dataset_sha256"] = digest(private)
    try:
        result["copy_wallet_review"] = wallet_review(args.paper_db)
    except (OSError, sqlite3.Error):
        result["copy_wallet_review"] = {
            "available": False,
            "reason": "wallet_ledger_unavailable",
        }
    publish(args.state_dir / "verified_dataset.json", private)
    publish(args.state_dir / "latest.json", result)
    print(
        encoded(
            {
                "verdict": result["verdict"],
                "verified": result["verified"],
                "proposal": bool(result["challenge"]),
            }
        )
    )


if __name__ == "__main__":
    main()
