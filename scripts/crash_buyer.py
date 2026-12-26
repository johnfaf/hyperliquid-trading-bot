#!/usr/bin/env python3
"""Run the crash buyer on its own, or see how it is doing.  Never real money.

    python -m scripts.crash_buyer run       # Keep running on paper; needs no keys and little memory
    python -m scripts.crash_buyer status
    python -m scripts.crash_buyer alarm     # Set up an email for when it stops
    python -m scripts.crash_buyer close     # Sell everything and stop for good

The same with orders on Hyperliquid's test network, which uses play money:

    python -m scripts.crash_buyer test-setup            # Save and check the key of a test-network API wallet
    python -m scripts.crash_buyer test-drill            # Fake a crash: buy, restart, sell, compare
    python -m scripts.crash_buyer run --test-orders     # status, alarm and close take --test-orders too

The main bot runs the paper version in the background.  deploy/crash-buyer/install.sh sets either up on
its own in a small container that restarts by itself.  See docs/crash-buyer.md.
"""
from __future__ import annotations

import argparse
import getpass
import json
import logging
import os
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
from src.trading import crash_alarm  # noqa: E402
from src.trading.crash_buyer import CrashBuyer, overdue, path_for, status  # noqa: E402

logger = logging.getLogger("crash_buyer")
TICK_S = 5.0
MIN_BALANCE = 1_200.0
TEST_BALANCE = 1_000.0   # What the test network's faucet gives


def key_file() -> Path:
    return path_for().with_name("testnet_key.json")


def account_file(args) -> Path:
    return args.file or (Path(config.DB_PATH).with_suffix(".crash_test.sqlite3") if args.test_orders else path_for())


def testnet(account_and_key):
    """The test network with this key, if the key is what it should be."""
    from src.trading.testnet import Lost, Testnet   # Only test orders need the signing packages

    try:
        venue = Testnet(*account_and_key)
        venue.check_key()
    except Lost as exc:
        raise SystemExit(f"The key could not be checked: {exc}") from None
    except ValueError as exc:
        raise SystemExit(f"This key cannot be used: {exc}") from None
    return venue


def saved_key(path: Path):
    from src.trading.testnet import load_key

    if not path.exists():
        raise SystemExit(f"no key at {path}; run: python -m scripts.crash_buyer test-setup")
    try:
        return load_key(path)
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"cannot use {path}: {exc}") from None


def run(args) -> int:
    balance = args.balance or (TEST_BALANCE if args.test_orders else config.CRASH_BUYER_BALANCE)
    least = TEST_BALANCE if args.test_orders else MIN_BALANCE
    if balance < least:
        raise SystemExit(f"--balance must be at least {least:,.0f}, or buys fall below Hyperliquid's $10 minimum")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stop = threading.Event()
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: stop.set())
    if args.test_orders:
        from src.trading.crash_orders import TestnetBuyer

        buyer = TestnetBuyer(account_file(args), testnet(saved_key(args.key)), balance)
    else:
        buyer = CrashBuyer(account_file(args), balance)
    logger.info("Crash buyer started in %s mode. Account file: %s", buyer.money, buyer.path)
    while not stop.wait(TICK_S):
        try:
            buyer.tick()
        except Exception:
            logger.exception("Crash buyer: this check failed; trying again")
    return 0


def test_setup(args) -> int:
    account = input("Address of your test-network account (0x...): ").strip()
    key = getpass.getpass("Private key of the API wallet made for it (stays hidden): ").strip()
    testnet((account, key))
    args.key.parent.mkdir(parents=True, exist_ok=True)
    with os.fdopen(os.open(args.key, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as out:
        os.fchmod(out.fileno(), 0o600)   # Also when an older file had other rights
        json.dump({"account": account, "key": key}, out)
    print(f"The key works, and only on the test network. Saved in {args.key}, readable by this user only.")
    return 0


def test_drill(args) -> int:
    from src.trading.crash_orders import drill
    from src.trading.testnet import Lost

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    path = path_for().with_name(f"drill-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}.sqlite3")
    try:
        return 0 if drill(testnet(saved_key(args.key)), path, args.coins, time.sleep) else 1
    except (Lost, ValueError) as exc:
        raise SystemExit(f"The drill stopped: {exc}") from exc


def alarm(args) -> int:
    path = account_file(args)
    if not path.exists():
        raise SystemExit(f"no account at {path}; the bot creates it when it runs")
    print("Email alarm: Healthchecks.io sends you an email when this crash buyer stops. It is free.\n"
          "Sign up at https://healthchecks.io with your email address, and open the link it sends you.\n"
          "Then copy the address beside \"My First Check\". It starts with https://hc-ping.com/\n"
          "If another crash buyer uses that one already, click Add Check and take the new one's.")
    try:
        while pasted := input("Paste the address, or press Enter to skip this: ").strip():
            try:
                crash_alarm.arm(path, pasted)
            except crash_alarm.Unsent as exc:
                print(f"That did not work: {exc}.")
                continue
            print("The alarm is set. You should get two emails: a test alarm, DOWN, about now, and UP within ten\n"
                  "minutes, when the crash buyer reports that it is ready. If not, look in your spam folder.")
            return 0
    except EOFError:
        print("\nThere is no terminal to answer in. With Docker, use: docker exec -it")
    print("Nothing was changed.")
    return 0


def close(args) -> int:
    path = account_file(args)
    if not path.exists():
        raise SystemExit(f"no account at {path}")
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.execute("UPDATE account SET stopped_ms = COALESCE(stopped_ms, ?)", (int(time.time() * 1000),))
        seen = db.execute("SELECT seen_ms FROM account").fetchone()[0]
    print("It buys nothing more, and sells everything " + (
        "within a minute or two." if time.time() - seen / 1000 < 180 else "when it runs again. It is NOT RUNNING now."))
    return 0


def _day(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M")


def show(args) -> int:
    path = account_file(args)
    if not path.exists():
        raise SystemExit(f"no account at {path}; the bot creates it when it runs")
    s = status(path)
    age = time.time() - s["seen_ms"] / 1000
    print(f"{'Paper' if s['orders'] is None else 'Test-network'} account: ${s['value']:,.2f} from ${s['start']:,.2f} since "
          f"{_day(s['started_ms'])[:10]} ({s['value'] / s['start'] - 1:+.1%}), lowest {s['lowest'] / s['start'] - 1:+.1%}")
    if not s["seen_ms"] or age > 180:
        print("NOT RUNNING: " + (f"last price check {_day(s['seen_ms'])} UTC" if s["seen_ms"] else "no price check yet"))
    if s["stopped_ms"]:
        print(f"Stopped for good on {_day(s['stopped_ms'])} UTC, by the loss limit or the close command")
    if late := overdue(s, s["trades"], int(time.time() * 1000)):
        print(f"LATE: it could not sell {', '.join(late)} in time, and keeps trying")
    if s["btc_dip"] is not None and s["btc_needs"] is not None:
        print(f"Bitcoin is {s['btc_dip']:+.2%} from its hourly average; buying starts at {s['btc_needs']:+.2%}")
    else:
        print("Not ready to buy: it has too little price history yet")
    armed = crash_alarm.file_for(path)
    if not armed.exists():
        print(f"Email alarm: off. How to set it up: {crash_alarm.GUIDE}")
    elif age <= 180 and time.time() - armed.stat().st_mtime > 180:
        print(f"Email alarm: NOT WORKING since {_day(armed.stat().st_mtime * 1000)} UTC. What to do: {crash_alarm.GUIDE}")
    else:
        print("Email alarm: on")
    print(f"{s['closed']} finished trades on {s['crash_days']} crash days, {s['open']} open")
    if s["orders"]:
        print("Orders: " + ", ".join(f"{s['orders'].get(state, 0)} {words}" for state, words in (
            ("done", "traded"), ("refused", "traded nothing"), ("sent", "waiting for an answer"))))
    if s["refused"]:
        print(f"The last one that traded nothing: {s['refused']['coin']}, {_day(s['refused']['at_ms'])}, {s['refused']['note']}")
    if s["closed"]:
        print(f"Won {s['won'] / s['closed']:.0%}, average {s['average']:+.2%} a trade after costs")
    if s["orders"] is not None:
        print("Prices there are not real, so only the orders matter, not the result")
    elif s["book_cost"] is not None:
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
    shared.add_argument("--file", type=Path, help="the account file")
    shared.add_argument("--test-orders", action="store_true", help="play money on Hyperliquid's test network")
    key = argparse.ArgumentParser(add_help=False)
    key.add_argument("--key", type=Path, default=key_file(), help="where the test-network key is kept")
    start = commands.add_parser("run", parents=[shared, key], help="watch prices and trade until stopped")
    start.add_argument("--balance", type=float, help="for a new account file")
    start.set_defaults(action=run)
    look = commands.add_parser("status", parents=[shared], help="results so far")
    look.add_argument("--last", type=int, default=20, help="how many trades to list")
    look.set_defaults(action=show)
    commands.add_parser("alarm", parents=[shared], help="set up an email for when it stops").set_defaults(action=alarm)
    commands.add_parser("close", parents=[shared], help="sell everything and stop for good").set_defaults(action=close)
    commands.add_parser("test-setup", parents=[key], help="save a test-network key").set_defaults(action=test_setup)
    test = commands.add_parser("test-drill", parents=[key], help="buy, restart, sell and compare, in about a minute")
    test.add_argument("--coins", type=int, default=6)
    test.set_defaults(action=test_drill)
    args = parser.parse_args(argv)
    return args.action(args)


if __name__ == "__main__":
    raise SystemExit(main())
