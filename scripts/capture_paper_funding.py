"""Read-only public Hyperliquid capture for the paper funding model."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import closing
from datetime import UTC, datetime
import json
from pathlib import Path
import sqlite3

from scripts.fetch_hyperliquid_replay_market import post
from src.core.clock_provider import utc_now
from src.trading.funding_gap_diagnostics import frozen_missing_hours, settlement_rows
from src.trading.paper_funding import FundingLedger, HOUR, MODEL, ORACLE_MAX_AGE, ledger_path, millis
from src.trading.paper_reporting import fields

RECENT_CLOSE_MS = 2 * HOUR
MAX_ROWS = 2000
MAX_LATE_ONLY_ASSETS = 4


def _read(path):
    return sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True, timeout=2)


def _capture_work(path, now):
    active, closed = defaultdict(set), defaultdict(set)
    settled_hour = now//HOUR*HOUR
    with closing(_read(path)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        open_rows = db.execute("""
            SELECT coin,opened_at,metadata FROM paper_trades WHERE status='open' LIMIT ?
        """, (MAX_ROWS+1,)).fetchall()
        if len(open_rows) > MAX_ROWS:
            raise ValueError("too many open positions for bounded funding capture")
        for trade in open_rows:
            opened = millis(trade["opened_at"])
            if (opened is not None and opened <= now and trade["coin"]
                    and fields(trade["metadata"]).get("paper_funding_model") == MODEL):
                first = max((opened//HOUR+1)*HOUR, settled_hour-47*HOUR)
                if first <= settled_hour:
                    active[trade["coin"]].update(range(first, settled_hour+HOUR, HOUR))
        # The recent positional ledger is ordered by close time. Only canonical
        # modeled closes with a genuine frozen gap are eligible for late capture.
        cutoff = datetime.fromtimestamp((now-RECENT_CLOSE_MS)/1000, UTC).isoformat()
        recent = db.execute("""
            SELECT coin,opened_at,closed_at,metadata FROM paper_trades
            WHERE status='closed' AND closed_at>=? ORDER BY closed_at DESC LIMIT ?
        """, (cutoff, MAX_ROWS+1)).fetchall()
        if len(recent) > MAX_ROWS:
            raise ValueError("too many recent closes for bounded funding capture")
        for trade in recent:
            ended = millis(trade["closed_at"])
            if ended is None or not now-RECENT_CLOSE_MS <= ended <= now or not trade["coin"]:
                continue
            for hour in frozen_missing_hours(trade, fields(trade["metadata"])):
                if settled_hour-2*HOUR <= hour <= settled_hour:
                    closed[trade["coin"]].add(hour)
    return active, closed


def _requests(ledger, active, closed, now):
    coins = sorted(active) + sorted(closed.keys() - active.keys())

    def scan(db):
        late_only = 0
        for coin in coins:
            if coin not in active and late_only >= MAX_LATE_ONLY_ASSETS:
                break
            hours = active.get(coin, set()) | closed.get(coin, set())
            oracle, rates = settlement_rows(db, coin, min(hours), max(hours)) if db is not None else ({}, {})
            recorded = {hour for hour, (_, received, _) in rates.items() if received <= now}
            late = {hour for hour in closed.get(coin, set()) if type(oracle.get(hour)) is int
                    and 0 < hour-oracle[hour] <= ORACLE_MAX_AGE}
            missing = (active.get(coin, set()) | late) - recorded
            if missing:
                late_only += coin not in active
                yield coin, min(missing), min(now, max(missing)+HOUR-1), missing, bool(late & missing)

    if not ledger.path.exists():
        return list(scan(None))
    with closing(_read(ledger.path)) as db:
        db.execute("BEGIN")
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='paper_funding_rates'").fetchone():
            return list(scan(None))
        return list(scan(db))


def capture(path, *, send=post, clock=utc_now):
    ledger = FundingLedger(ledger_path(path))
    now = millis(clock())
    target = (now//HOUR+1)*HOUR
    oracle_count = 0
    if 0 < target-now <= ORACLE_MAX_AGE:
        meta, contexts = send({"type": "metaAndAssetCtxs"})
        universe = meta["universe"]
        if len(universe) != len(contexts):
            raise ValueError("asset contexts do not match the public universe")
        prices = {m["name"]: c.get("oraclePx") for m, c in zip(universe, contexts, strict=True)}
        received = millis(clock())
        if received < target:
            ledger.record(observed_ms=received, oracle_prices=prices)
            oracle_count = len(prices)
    active, closed = _capture_work(path, now)
    count = late_requests = 0
    for coin, first, last, missing, late in _requests(ledger, active, closed, now):
        rows = send({"type": "fundingHistory", "coin": coin, "startTime": first, "endTime": last})
        if not isinstance(rows, list) or any(not isinstance(row, dict) or row.get("coin") != coin or
                                              type(row.get("time")) is not int or not first <= row["time"] <= last
                                              for row in rows):
            raise ValueError("settlement response exceeds requested coin or time range")
        rows = [row for row in rows if row["time"]//HOUR*HOUR in missing]
        ledger.record(observed_ms=millis(clock()), rates=rows)
        count += len(rows)
        late_requests += late
    return {"state": "ok", "oracle_assets": oracle_count, "published_rate_rows": count,
            "tracked_assets": len(active), "late_receipt_requests": late_requests}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--paper-db", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(capture(args.paper_db)))


if __name__ == "__main__":
    main()
