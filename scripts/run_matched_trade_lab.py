"""Declare and evaluate a matched BTC candle study without broker connectivity."""
from argparse import ArgumentParser
from datetime import UTC, datetime
from hashlib import file_digest, sha256
import json
from pathlib import Path

from scripts.run_hyperliquid_exit_replay import load_market, offline_runtime
from src.backtest.candle_exit_replay import arena_decisions
from src.backtest.matched_trade_lab import _utc, compare, encode_plan, plan, read_plan, window_market


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    freeze = sub.add_parser("freeze")
    rehearsal = sub.add_parser("rehearse")
    run = sub.add_parser("run")
    for command in (freeze, rehearsal):
        command.add_argument("--from", dest="start", required=True)
        command.add_argument("--until", dest="end", required=True)
    for command in (rehearsal, run):
        command.add_argument("--market", required=True, type=Path)
        command.add_argument("--market-sha256", required=True)
    for command in (freeze, run):
        command.add_argument("--plan", required=True, type=Path)
    run.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    now = datetime.now(UTC)
    if args.action == "freeze":
        raw = encode_plan(plan(args.start, args.end, now=now))
        with args.plan.open("xb") as target:
            target.write(raw)
        print(sha256(raw).hexdigest())
        return
    start, end = (read_plan(args.plan, args.plan_sha256, now=now) if args.action == "run"
                  else (_utc(args.start), _utc(args.end)))
    if end > now:
        parser.error("market window must have ended")
    path = args.market.resolve(strict=True)

    def capture_hash():
        if path.stat().st_size > 128_000_000 or any(path.with_name(path.name + ext).exists()
                                                   for ext in ("-wal", "-journal")):
            raise ValueError("use a bounded standalone SQLite capture without sidecars")
        with path.open("rb") as source:
            return file_digest(source, "sha256").hexdigest()

    if capture_hash() != args.market_sha256:
        parser.error("market capture SHA-256 mismatch")
    with offline_runtime():
        meta, _, markets = load_market(path)
        if capture_hash() != args.market_sha256:
            parser.error("market capture changed while being read")
        if not start.timestamp()*1000 >= meta["start_ms"] or not end.timestamp()*1000 <= meta["end_ms"]:
            parser.error("study window is outside the capture's covered period")
        if not meta["end_ms"] <= meta["captured_ms"] <= int(now.timestamp()*1000):
            parser.error("invalid capture time")
        bars, funding = markets["BTC"]
        bars = window_market(bars, funding, start, end)
        result = compare(bars, arena_decisions("BTC", bars), funding, start, end)
    result.update(study="declared_holdout" if args.action == "run" else "historical_rehearsal",
                  market_sha256=args.market_sha256, plan_sha256=getattr(args, "plan_sha256", None),
                  start=start.isoformat(), end_exclusive=end.isoformat(),
                  control="Frozen Arena trend research signal; not the running paper portfolio")
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
