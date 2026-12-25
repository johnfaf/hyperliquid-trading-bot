#!/usr/bin/env python3
"""Run the crash buyer on its own, or see how it is doing.  Paper money only.

    python -m scripts.crash_buyer run       # Keep running; needs no keys and little memory
    python -m scripts.crash_buyer status

The main bot runs it in the background.  deploy/crash-buyer/install.sh sets it up on its own
in a small container that restarts by itself.  See docs/crash-buyer.md.
"""
from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src.trading.crash_buyer import CrashBuyer, path_for, status  # noqa: E402

logger = logging.getLogger("crash_buyer")
TICK_S = 5.0
MIN_BALANCE = 1_200.0


def run(args) -> int:
    if args.balance < MIN_BALANCE:
        raise SystemExit(f"--balance must be at least {MIN_BALANCE:,.0f}, or buys fall below Hyperliquid's $10 minimum")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stop = threading.Event()
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: stop.set())
    buyer = CrashBuyer(args.file, args.balance)
    logger.info("Crash buyer started in paper mode. Account file: %s", buyer.path)
    while not stop.wait(TICK_S):
        try:
            buyer.tick()
        except Exception:
            logger.exception("Crash buyer: this check failed; trying again")
    return 0


def _day(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M")


def show(args) -> int:
    if not args.file.exists():
        raise SystemExit(f"no account at {args.file}; the bot creates it when it runs")
    s = status(args.file)
    age = time.time() - s["seen_ms"] / 1000
    print(f"Paper account: ${s['value']:,.2f} from ${s['start']:,.2f} since {_day(s['started_ms'])[:10]} "
          f"({s['value'] / s['start'] - 1:+.1%}), lowest {s['lowest'] / s['start'] - 1:+.1%}")
    if not s["seen_ms"] or age > 180:
        print("NOT RUNNING: " + (f"last price check {_day(s['seen_ms'])} UTC" if s["seen_ms"] else "no price check yet"))
    if s["stopped_ms"]:
        print(f"Stopped for good on {_day(s['stopped_ms'])} UTC because the loss limit was reached")
    if s["btc_dip"] is not None and s["btc_needs"] is not None:
        print(f"Bitcoin is {s['btc_dip']:+.2%} from its hourly average; buying starts at {s['btc_needs']:+.2%}")
    print(f"{s['closed']} finished trades on {s['crash_days']} crash days, {s['open']} open")
    if s["closed"]:
        print(f"Won {s['won'] / s['closed']:.0%}, average {s['average']:+.2%} a trade after costs")
    if s["book_cost"] is not None:
        print(f"Order books cost {s['book_cost']:.2%} per side; the test assumed 0.15%")
    for t in s["trades"][-args.last:]:
        result = (f"sold {_day(t['closed_ms'])}  {t['net'] / (t['quantity'] * t['entry']):+7.2%}  ${t['net']:+.2f}"
                  if t["closed_ms"] else f"open until {_day(t['due_ms'])}")
        print(f"  {_day(t['opened_ms'])}  {t['coin']:<9} ${t['quantity'] * t['entry']:>6.0f} at {t['entry']:<12g} {result}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--file", type=Path, default=path_for(), help="the account file")
    start = commands.add_parser("run", parents=[shared], help="watch prices and trade on paper until stopped")
    start.add_argument("--balance", type=float, default=config.CRASH_BUYER_BALANCE, help="for a new account file")
    start.set_defaults(action=run)
    look = commands.add_parser("status", parents=[shared], help="results so far")
    look.add_argument("--last", type=int, default=20, help="how many trades to list")
    look.set_defaults(action=show)
    args = parser.parse_args(argv)
    return args.action(args)


if __name__ == "__main__":
    raise SystemExit(main())
