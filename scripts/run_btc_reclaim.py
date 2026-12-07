"""Freeze or score the read-only BTC reclaim comparison."""

from argparse import ArgumentParser
from contextlib import closing
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
import re
import time

from scripts.capital_challenger_sources import Client, funding_values, readonly, timestamp
from src.backtest import btc_reclaim
from src.backtest.btc_reclaim import DAY, HOUR, MINUTE, RULE, WARMUP, Quote, candidates, paired_net, summarize
from src.learning.research_trials import canonical, read_pinned
from src.trading.paper_funding import FundingLedger, ORACLE_MAX_AGE, RATE_MAX_JITTER


FIELDS = "at, session, bid, ask, bid_usd, ask_usd, book_venue_ms, book_received_ms"
FINAL_WAIT = 20 * MINUTE


def source_pins():
    files = ("scripts/run_btc_reclaim.py", "scripts/capital_challenger_sources.py", "src/backtest/btc_reclaim.py",
             "src/backtest/candle_entry_replay.py", "src/signals/flow_absorption.py", "src/trading/paper_funding.py")
    root = Path(__file__).resolve().parent.parent
    if Path(btc_reclaim.__file__).resolve() != root / "src/backtest/btc_reclaim.py":
        raise ValueError("unexpected rule source")
    return {name: sha256((root / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for name in files}


def freeze(revision, now):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("use the full attested Git revision")
    start = (now // HOUR + 1) * HOUR
    return {"rule": RULE, "source": source_pins(), "release": revision, "registered_ms": now,
            "start_ms": start, "end_ms": start + DAY * RULE["forward_days"]}


def check_registration(value, now):
    recorded = value["registered_ms"]
    if type(recorded) is not int or not 0 < recorded <= now or value != freeze(value["release"], recorded):
        raise ValueError("registration must predate observation and match the frozen source and rule")
    return value["start_ms"], value["end_ms"]


def write_once(path, value):
    raw = (canonical(value) + "\n").encode("ascii")
    with path.open("xb") as f:
        f.write(raw)
    return sha256(raw).hexdigest()


def usable(row):
    if row is None or any(x is None for x in row):
        return None
    return Quote(*row)


def collect_funding(path, now, start, end, client, clock):
    """Sample only live, pre-boundary oracle prices and published BTC rates."""
    if not start <= now < end:
        return "outside_window"
    current = now // HOUR * HOUR
    next_hour = current + HOUR
    if next_hour < end and 0 < next_hour - now <= ORACLE_MAX_AGE:
        _, oracle = client.btc_context()
        received = clock()
        if not now <= received < next_hour or not isfinite(oracle) or oracle <= 0:
            raise ValueError("missed the oracle observation window")
        FundingLedger(path).record(observed_ms=received, oracle_prices={"BTC": oracle})
        return "oracle_observed"
    if start < current and now < current + FINAL_WAIT:
        rates = [r for r in client.funding(current, next_hour)
                 if r.get("coin") == "BTC" and type(r.get("time")) is int
                 and current <= r["time"] <= current + RATE_MAX_JITTER]
        received = clock()
        if not rates or not now <= received < current + FINAL_WAIT:
            raise ValueError("the current funding settlement is late or unavailable")
        FundingLedger(path).record(observed_ms=received, rates=rates)
        return "funding_observed"
    return "no_observation_due"


def result(books_path, funding_path, start, end, cutoff, *, forward_complete):
    rows = []
    with closing(readonly(books_path)) as db:
        db.execute("BEGIN")
        frames = db.execute(f"""SELECT {FIELDS} FROM frames WHERE coin='BTC' AND at>=? AND at<?
            AND at % ?=0 AND state='ready' ORDER BY at""", (start - WARMUP, end, MINUTE))
        events, counts = candidates((q for frame in frames if (q := usable(frame)) is not None), start, end)
        funding = funding_values(funding_path, start, cutoff) if events else {}

        def quote(at):
            return usable(db.execute(f"SELECT {FIELDS} FROM frames WHERE coin='BTC' AND at=? AND state='ready'",
                                     (at,)).fetchone())

        for event in events:
            entry, exit_ = quote(event.entry), quote(event.exit)
            net, reason = paired_net(event, entry, exit_, funding)
            if reason:
                counts[reason] += 1
            rows.append({"shock": asdict(event.shock), "decision_ms": event.decision.at,
                         "decision_book": asdict(event.decision), "entry_ms": event.entry, "exit_ms": event.exit,
                         "entry": asdict(entry) if entry else None, "exit": asdict(exit_) if exit_ else None,
                         "funding_usd_per_coin": {h: funding.get(h) for h in
                                                  range((event.entry // HOUR + 1) * HOUR, event.exit + 1, HOUR)},
                         "net": net, "unmeasured_reason": reason})
    measured = [row for row in rows if row["net"] is not None]
    return {**summarize(measured, start=start, end=end, counts=counts, forward_complete=forward_complete),
            "rule": RULE, "start_ms": start, "end_ms": end, "as_of_ms": cutoff, "events": rows}


def main():
    p = ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    record = sub.add_parser("register", help="freeze the next 35 days from the next UTC hour")
    record.add_argument("--revision", required=True)
    record.add_argument("--out", required=True, type=Path)
    capture = sub.add_parser("capture-funding", help="record current public funding inputs in the private study ledger")
    capture.add_argument("--state", required=True, type=Path)
    historical = sub.add_parser("rehearse", help="run a historical diagnostic, never a forward result")
    historical.add_argument("--start", type=timestamp, required=True)
    historical.add_argument("--end", type=timestamp, required=True)
    forward = sub.add_parser("forward", help="check registration or score after the full window matures")
    forward.add_argument("--registration", required=True, type=Path)
    forward.add_argument("--registration-sha256", required=True)
    for cmd in (historical, forward):
        cmd.add_argument("--quotes-db", type=Path, required=True)
        cmd.add_argument("--funding-db", type=Path, required=True)
        cmd.add_argument("--out", type=Path, help="write an immutable JSON report instead of printing it")
    args = p.parse_args()
    now = time.time_ns() // 1_000_000
    if args.action == "register":
        value = freeze(args.revision, now)
        digest = write_once(args.out, value)
        print(canonical({"registration_sha256": digest, "start_ms": value["start_ms"], "end_ms": value["end_ms"]}))
        return
    if args.action == "capture-funding":
        state = args.state.resolve(strict=True)
        pin = (state / "registration.sha256").read_text(encoding="ascii").strip()
        start, end = check_registration(read_pinned(state / "registration.json", pin), now)
        if now >= end:
            (state / "capture-finished").touch()
        status = collect_funding(state / "funding.sqlite3", now, start, end, Client(),
                                 lambda: time.time_ns() // 1_000_000)
        print(canonical({"state": status, "at_ms": now}))
        return
    if args.action == "forward":
        registration = read_pinned(args.registration, args.registration_sha256)
        start, end = check_registration(registration, now)
        if args.funding_db.resolve() != args.registration.resolve().with_name("funding.sqlite3"):
            p.error("use the private funding.sqlite3 next to the pinned registration for the forward score")
        if now < end + FINAL_WAIT:
            print(canonical({"state": "scheduled" if now < start else "collecting", "start_ms": start, "end_ms": end,
                             "earliest_score": datetime.fromtimestamp((end + FINAL_WAIT) / 1000, UTC).isoformat(),
                             "paper_approved": False, "live_approved": False}))
            return
        cutoff = end + FINAL_WAIT
    else:
        start, end = args.start, args.end
        if not (0 < start < end <= now - FINAL_WAIT and end - start <= RULE["forward_days"] * DAY
                and start % HOUR == end % HOUR == 0):
            p.error("use past UTC-hour boundaries with a maximum 35-day span and settled data")
        cutoff = end + FINAL_WAIT
    scored = result(args.quotes_db, args.funding_db, start, end, cutoff, forward_complete=args.action == "forward")
    if args.action == "forward":
        scored["registration_sha256"] = args.registration_sha256
    if args.out:
        digest = write_once(args.out, scored)
        print(canonical({"report_sha256": digest, **{k: v for k, v in scored.items() if k != "events"}}))
    else:
        print(canonical(scored))


if __name__ == "__main__":
    main()
