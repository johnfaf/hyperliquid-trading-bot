#!/usr/bin/env python3
"""See how the joint account is doing: the crash buyer, the index dip buyer and Hyperliquid's own pool.  Paper money only.

    python -m scripts.joint_account status
    python -m scripts.joint_account close     # Take everything out and stop for good

The main bot runs it in the background.  See docs/joint-account.md.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src.trading.joint_account import PARTS, path_for, status, stop  # noqa: E402


def account_file(args) -> Path:
    path = args.file or path_for()
    if not path.exists():
        raise SystemExit(f"no account at {path}; the bot creates it when it runs")
    return path


def close(args) -> int:
    with closing(sqlite3.connect(account_file(args), timeout=10)) as db, db:
        stop(db, int(time.time() * 1000))
    print("It has taken everything out and stopped for good. The accounts that it followed go on.")
    return 0


def _dollars(amount: float) -> str:
    return f"{'-' if amount < 0 else '+'}${abs(amount):,.2f}"


def show(args) -> int:
    s = status(account_file(args))
    day = datetime.fromtimestamp(s["started_ms"] / 1000, timezone.utc).date()
    print(f"Paper account: ${s['value']:,.2f} from ${s['start']:,.2f} since {day} ({s['value'] / s['start'] - 1:+.1%}), "
          f"lowest {s['lowest'] / s['start'] - 1:+.1%}")
    print(f"After ${config.JOINT_ACCOUNT_SERVER_COST:g} a month for the server: ${s['value'] - s['server']:,.2f} "
          f"({(s['value'] - s['server']) / s['start'] - 1:+.1%})")
    if s["state"] == "not running":
        print("NOT RUNNING: " + (f"last look {datetime.fromtimestamp(s['seen_ms'] / 1000, timezone.utc):%Y-%m-%d %H:%M} UTC" if s["seen_ms"] else "no look yet"))
    if s["state"] == "asking":
        print("WAITS: the exchange gives no answer about the pool")
    if s["stopped_ms"]:
        print(f"Stopped for good on {datetime.fromtimestamp(s['stopped_ms'] / 1000, timezone.utc):%Y-%m-%d %H:%M} UTC, by the loss limit or the close command")
        return 0
    for name in s["silent"]:
        print(f"WAITS: it does not hear from the {name}")
    if s["state"] == "pool":
        print(f"POOL: it is {s['fall']:.1%} below its best value")
    print(f"In the pool: ${s['pool']:,.2f}, {s['pool'] / s['value']:.0%} of it. In the market: ${s['invested']:,.2f}, carried by ${s['value'] - s['pool']:,.2f} outside the pool")
    print("Each part brought: " + ", ".join(f"{name} {_dollars(s['brought'][part])}" for part, name in PARTS.items()))
    for week in s["weeks"][:args.weeks]:
        print(f"  Week from {week['monday']}: " + ", ".join(f"{name} {_dollars(week[part])}" for part, name in PARTS.items())
              + f". Account ${week['value']:,.2f} ({week['value'] / week['before'] - 1:+.1%})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, action, words in (("status", show, "results so far"), ("close", close, "take everything out and stop for good")):
        command = commands.add_parser(name, help=words)
        command.add_argument("--file", type=Path, help="the account file")
        if action is show:
            command.add_argument("--weeks", type=int, default=8, help="how many weeks to list")
        command.set_defaults(action=action)
    args = parser.parse_args(argv)
    return args.action(args)


if __name__ == "__main__":
    raise SystemExit(main())
