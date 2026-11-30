"""Verified-only evidence and a non-executing, skip-only BTC-short trial."""

from collections import Counter
from contextlib import closing
from datetime import UTC, datetime, timedelta
from math import fsum, isfinite
from pathlib import Path
import re

from src.data.decision_coverage import open_readonly
from src.learning.strategy_evidence import VERSION_RE, _outcome
from src.trading.paper_reporting import fields

PROTOCOL = "btc_short_skip_challenger_v1"
SOURCE = "strategy:scalping"
THRESHOLDS = (0.50, 0.60, 0.70)
MIN_TRADES = 30
MIN_DAYS = 10
MIN_SKIPPED = 5
MIN_KEPT = 15
REFERENCE_RISK = 75.0
MAX_ROWS = 2_000
RECEIPT_LAG = timedelta(minutes=5)
EMBARGO = timedelta(days=1)
TRIAL_WINDOW = timedelta(days=90)
REVIEW_LAG = timedelta(days=7)


def aware(value):
    try:
        dt = datetime.fromisoformat(value)
        return dt.astimezone(UTC) if dt.utcoffset() is not None else None
    except (TypeError, ValueError, OverflowError):
        return None


def rule_identity(meta):
    identity = fields(meta.get("strategy_evidence"))
    version, build = identity.get("version"), identity.get("build_revision")
    if (
        identity.get("source_key") != SOURCE
        or identity.get("route") != "strategy"
        or not identity.get("instance")
        or meta.get("source_key") != SOURCE
        or not isinstance(version, str)
        or not VERSION_RE.fullmatch(version)
        or not isinstance(build, str)
        or not re.fullmatch(r"[0-9a-f]{40}", build)
    ):
        return None
    return [str(identity["instance"]), version], build


def point_in_time(trade, identity, decision_id, links, now):
    if len(links) != 1 or links[0]["decision_id"] != decision_id:
        return None, "missing_or_reused_decision"
    decision = links[0]
    observed, opened = aware(decision["created_at"]), aware(trade["opened_at"])
    confidence = decision["raw_confidence"]
    if (
        decision["coin"] != "BTC"
        or decision["side"] != "short"
        or decision["source_key"] != SOURCE
        or decision["firewall_decision"] != "approved"
        or observed is None
        or opened is None
        or not observed <= opened <= now
        or type(confidence) not in (int, float)
        or not isfinite(confidence)
        or not 0 <= confidence <= 1
    ):
        return None, "unverified_entry_inputs"
    return {
        "trade_id": trade["id"],
        "decision_id": decision["decision_id"],
        "cohort": identity[0],
        "build": identity[1],
        "confidence": confidence,
        "decision_utc": observed.isoformat(),
        "opened_utc": opened.isoformat(),
        "status": trade["status"],
    }, None


def load_dataset(path, now):
    with closing(open_readonly(Path(path))) as db:
        db.execute("BEGIN")
        rows = db.execute(
            """
            SELECT * FROM paper_trades
            WHERE coin='BTC' AND side='short'
              AND julianday(opened_at) >= julianday(?) AND julianday(opened_at) <= julianday(?)
              AND json_valid(metadata) AND json_extract(metadata,'$.source')='strategy'
              AND json_extract(metadata,'$.strategy_type')='scalping'
            ORDER BY julianday(opened_at), id LIMIT ?
        """,
            ((now - timedelta(days=180)).isoformat(), now.isoformat(), MAX_ROWS + 1),
        ).fetchall()
        if len(rows) > MAX_ROWS:
            raise ValueError("verified research window exceeds the read limit")
        verified, candidates, unverified, exclusions = [], [], [], Counter()
        latest = None
        closed = sum(row["status"] == "closed" for row in rows)
        for row in rows:
            meta = fields(row["metadata"])
            identity = rule_identity(meta)
            latest = identity[0] if identity else None
            if not identity:
                exclusions["missing_exact_rule"] += 1
                continue
            links = db.execute(
                """
                SELECT decision_id,created_at,raw_confidence,source_key,coin,side,firewall_decision
                FROM decision_snapshots WHERE paper_trade_id=? LIMIT 2
            """,
                (row["id"],),
            ).fetchall()
            entry, reason = point_in_time(
                row, identity, meta.get("decision_id"), links, now
            )
            if not entry:
                exclusions[reason] += 1
                opened_at = aware(row["opened_at"])
                if opened_at is not None:
                    unverified.append(
                        {"cohort": latest, "opened_utc": opened_at.isoformat()}
                    )
                continue
            candidates.append(entry)
            if row["status"] != "closed":
                continue
            closed_at = aware(row["closed_at"])
            if closed_at is None or closed_at > now:
                exclusions["unverified_close_time"] += 1
                continue
            outcome, reason = _outcome(row, meta)
            if reason:
                exclusions[reason] += 1
                continue
            notional = (
                float(row["entry_price"]) * float(row["size"]) * float(row["leverage"])
            )
            if not isfinite(notional) or notional <= 0.0:
                exclusions["invalid_entry_notional"] += 1
                continue
            net, stress = [value / notional * REFERENCE_RISK for value in outcome[:2]]
            if not isfinite(net) or not isfinite(stress):
                exclusions["invalid_normalized_outcome"] += 1
                continue
            verified.append(
                {
                    **entry,
                    "closed_utc": closed_at.isoformat(),
                    "actual_net": outcome[0],
                    "net": net,
                    "stress": stress,
                }
            )
    return {
        "verified": verified,
        "candidates": candidates,
        "exclusions": dict(exclusions),
        "unverified": unverified,
        "latest_cohort": latest,
        "closed": closed,
    }


def ordered(rows):
    return sorted(rows, key=lambda row: (row["closed_utc"], row["trade_id"]))


def drawdown(values):
    balance = peak = worst = 0.0
    for value in values:
        balance += value
        peak = max(balance, peak)
        worst = max(worst, peak - balance)
    return worst


def compare(rows, picks):
    rows = ordered(rows)
    current = [row["stress"] for row in rows]
    kept = [row["stress"] if picks[row["trade_id"]] == "keep" else 0.0 for row in rows]
    skipped = sum(picks[row["trade_id"]] == "skip" for row in rows)
    net = fsum(kept)
    return {
        "opportunities": len(rows),
        "days": len({r["closed_utc"][:10] for r in rows}),
        "kept": len(rows) - skipped,
        "skipped": skipped,
        "current_net": fsum(current) if rows else None,
        "challenger_net": net if rows else None,
        "lift": net - fsum(current) if rows else None,
        "without_best": net - max([0.0, *kept]) if rows else None,
        "current_drawdown": drawdown(current) if rows else None,
        "challenger_drawdown": drawdown(kept) if rows else None,
    }


def rank_ready(metrics):
    return (
        metrics["opportunities"] >= MIN_TRADES
        and metrics["days"] >= MIN_DAYS
        and metrics["skipped"] >= MIN_SKIPPED
        and metrics["kept"] >= MIN_KEPT
    )


def improves(metrics):
    return (
        metrics["lift"] is not None
        and metrics["lift"] > 0.0
        and metrics["without_best"] > 0.0
        and metrics["challenger_drawdown"] <= metrics["current_drawdown"]
    )


def train(dataset, now):
    cohort = dataset["latest_cohort"]
    cutoff = (now - EMBARGO).isoformat()
    settled = ordered(
        [
            r
            for r in dataset["verified"]
            if r["cohort"] == cohort and r["closed_utc"] <= cutoff
        ]
    )
    records = []
    for threshold in THRESHOLDS:
        picks = {
            r["trade_id"]: "keep" if r["confidence"] >= threshold else "skip"
            for r in settled
        }
        metrics = compare(settled, picks)
        records.append(
            {
                "threshold": threshold,
                **metrics,
                "qualifies": rank_ready(metrics) and improves(metrics),
            }
        )
    eligible = [r for r in records if r["qualifies"]]
    pick = (
        max(eligible, key=lambda r: (r["lift"], -r["threshold"])) if eligible else None
    )
    return settled, records, pick


def make_decision(challenge, row, now):
    """Log only while the original paper trade is open and before seeing a close."""
    entry, armed = aware(row["opened_utc"]), aware(challenge["frozen_utc"])
    if (
        row["status"] != "open"
        or row["cohort"] != challenge["cohort"]
        or not armed < entry <= now <= entry + RECEIPT_LAG
        or now >= armed + TRIAL_WINDOW
    ):
        return None
    threshold = challenge["threshold"]
    keep = row["confidence"] >= threshold
    return {
        "trade_id": row["trade_id"],
        "decision_id": row["decision_id"],
        "policy": challenge["policy"],
        "seen_utc": now.isoformat(),
        "score": row["confidence"],
        "threshold": threshold,
        "action": "keep" if keep else "skip",
        "reason": "score_at_or_above_threshold" if keep else "score_below_threshold",
    }


def forward(dataset, challenge, receipts, now):
    armed = aware(challenge["frozen_utc"])
    end = armed + TRIAL_WINDOW
    review_at = end + REVIEW_LAG
    start = challenge["frozen_utc"]
    historical = [
        row
        for row in dataset["verified"]
        if row["cohort"] == challenge["cohort"]
        and start < row["opened_utc"] < end.isoformat()
        and row["closed_utc"] <= review_at.isoformat()
    ]
    due = sum(
        r["cohort"] == challenge["cohort"] and start < r["opened_utc"] < end.isoformat()
        for r in (*dataset["candidates"], *dataset["unverified"])
    )
    paired = []
    picks = {}
    for row in historical:
        receipt = receipts.get(row["trade_id"])
        seen = aware(receipt.get("seen_utc")) if receipt else None
        opened, closed = aware(row["opened_utc"]), aware(row["closed_utc"])
        threshold = challenge["threshold"]
        action = "keep" if row["confidence"] >= threshold else "skip"
        if (
            receipt
            and receipt["policy"] == challenge["policy"]
            and receipt["decision_id"] == row["decision_id"]
            and seen is not None
            and opened <= seen < min(closed, end)
            and seen <= opened + RECEIPT_LAG
            and receipt["threshold"] == threshold
            and receipt["score"] == row["confidence"]
            and receipt["action"] == action
        ):
            paired.append(row)
            picks[row["trade_id"]] = action
    metrics = compare(paired, picks)
    metrics.update(
        {
            "opportunities_due": due,
            "verified_due": len(historical),
            "missing_verified_outcome": due - len(historical),
            "missing_prior_receipts": len(historical) - len(paired),
            "review_utc": review_at.isoformat(),
        }
    )
    drift = dataset["latest_cohort"] != challenge["cohort"]
    if drift:
        return metrics, "Cohort changed; keep current"
    if now < review_at:
        return metrics, "Collecting forward evidence" if rank_ready(
            metrics
        ) else "Insufficient forward evidence"
    if not rank_ready(metrics) or len(paired) < due * 0.95:
        return metrics, "Trial ended; insufficient evidence"
    return metrics, "Ready for human review" if improves(metrics) else "Keep current"
