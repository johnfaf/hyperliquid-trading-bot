#!/usr/bin/env python3
"""See how the reward offers on Polymarket are doing.  Practice money only.

    python -m scripts.polymarket_rewards status
    python -m scripts.polymarket_rewards close     # Pull all offers, sell everything and stop for good
    python -m scripts.polymarket_rewards run       # Run them without the main bot

The main bot runs them in the background.  See docs/polymarket-rewards.md.
"""
from __future__ import annotations

import argparse
import logging
import signal
import sqlite3
import sys
import threading
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src.trading.polymarket_rewards import GAP_MS, PolymarketRewards, path_for, status  # noqa: E402

logger = logging.getLogger("polymarket_rewards")


def account_file(args) -> Path:
    path = args.file or path_for()
    if not path.exists():
        raise SystemExit(f"no account at {path}; the bot creates it when it runs")
    return path


def run(args) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stop = threading.Event()
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: stop.set())
    practice = PolymarketRewards(args.file or path_for(), config.POLYMARKET_REWARDS_BALANCE)
    logger.info("Reward offers started with practice money. Account file: %s", practice.path)
    while not stop.wait(5):
        try:
            practice.tick()
        except Exception:
            logger.exception("Reward offers: this check failed; trying again")
    return 0


def close(args) -> int:
    with closing(sqlite3.connect(account_file(args), timeout=10)) as db, db:
        db.execute("UPDATE account SET stopped_ms = COALESCE(stopped_ms, ?)", (int(time.time() * 1000),))
        seen = db.execute("SELECT seen_ms FROM account").fetchone()[0]
    print("It makes no new offers, and sells everything " + (
        "within a minute or two." if time.time() * 1000 - seen < GAP_MS else "when it runs again. It is NOT RUNNING now."))
    return 0


def _time(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M")


def show(args) -> int:
    s = status(account_file(args))
    print(f"Practice account: ${s['value']:,.2f} from ${s['start']:,.2f} since {_time(s['started_ms'])[:10]} "
          f"({s['value'] / s['start'] - 1:+.1%}), lowest {s['lowest'] / s['start'] - 1:+.1%}")
    if s["state"] == "not running":
        print("NOT RUNNING: " + (f"last look {_time(s['seen_ms'])} UTC" if s["seen_ms"] else "no look yet"))
    if s["stopped_ms"]:
        print(f"Stopped for good on {_time(s['stopped_ms'])} UTC, by the loss limit or the close command")
    if s["state"] == "starting":
        print("Comparing all questions for the first time; this takes some minutes")
    if s["state"] == "stuck":
        print(f"NO OFFERS: it could not choose questions since {_time(s['chosen_ms'])} UTC, and keeps trying")
    print(f"Rewards: ${s['paid']:,.2f} paid, ${s['today']:,.2f} earned today" + (
        f", ${s['a_day']:,.2f} a day on average" if s["a_day"] is not None else ""))
    print(f"Trading: ${s['traded']:+,.2f} in {len(s['trades'])} trades, {s['open']} still open")
    print(f"Offers: ${s['offered']:,.0f} in {len(s['offering'])} questions")
    for q in s["offering"][:args.last]:
        prices = " and ".join(f"{word} at {q[side]:.3f}".rstrip("0") for word, side in (("buys", "bid"), ("sells", "ask")) if q[side])
        print(f"  {q['text'][:60]:<60} {q['offered']:>5.0f} shares, {prices}; earned ${q['earned']:.2f}")
    for t in s["trades"][-args.last:]:
        state = f"done {_time(t['closed_ms'])}" if t["closed_ms"] else f"still has {abs(t['held']):.0f}"
        print(f"  {_time(t['opened_ms'])}  {'bought' if t['shares'] > 0 else 'sold'} {abs(t['shares']):.0f} at "
              f"{t['entry']:.3f}, {state}, ${t['net']:+.2f}  {t['text'][:60]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, action, words in (("status", show, "results so far"), ("run", run, "run without the main bot"),
                                ("close", close, "pull all offers, sell everything and stop for good")):
        command = commands.add_parser(name, help=words)
        command.add_argument("--file", type=Path, help="the account file")
        command.add_argument("--last", type=int, default=20, help="how many offers and trades to list")
        command.set_defaults(action=action)
    args = parser.parse_args(argv)
    return args.action(args)


if __name__ == "__main__":
    raise SystemExit(main())
