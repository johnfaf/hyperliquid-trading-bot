#!/usr/bin/env python3
"""Run the crash buyer on its own, or see how it is doing.

    python -m scripts.crash_buyer run       # Keep running on paper; needs no keys and little memory
    python -m scripts.crash_buyer status
    python -m scripts.crash_buyer alarm     # Set up an email for when it stops
    python -m scripts.crash_buyer close     # Sell everything and stop for good

The same with orders on Hyperliquid's test network, which uses play money:

    python -m scripts.crash_buyer test-setup            # Save and check the key of a test-network API wallet
    python -m scripts.crash_buyer test-drill            # Fake a crash: buy, restart, sell, compare
    python -m scripts.crash_buyer run --test-orders     # status, alarm and close take --test-orders too

With real money.  Buying stays locked until the other two have shown enough, see src/trading/crash_lock.py:

    python -m scripts.crash_buyer real-check            # What the lock still waits for
    python -m scripts.crash_buyer real-setup            # The key, the amount, your word, and a first trade of $11
    python -m scripts.crash_buyer run --real-orders     # status, alarm and close take --real-orders too

The main bot runs the paper version in the background.  deploy/crash-buyer/install.sh sets each up on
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
from src.trading import crash_alarm, crash_report  # noqa: E402
from src.trading.crash_buyer import STOP_AT, CrashBuyer, path_for, status  # noqa: E402
from src.trading.crash_lock import GUIDE, missing  # noqa: E402

logger = logging.getLogger("crash_buyer")
TICK_S = 5.0
MIN_BALANCE = 1_200.0
TEST_BALANCE = 1_000.0   # What the test network's faucet gives
FIRST_TRADE = 11.5       # Dollars.  The exchange takes no order under 10, and Bitcoin comes in steps
ACCOUNTS = {"paper": ".crash_buyer.sqlite3", "test": ".crash_test.sqlite3", "real": ".crash_real.sqlite3"}


def account_file(args) -> Path:
    return args.file or Path(config.DB_PATH).with_suffix(ACCOUNTS[args.kind])


def key_file(args) -> Path:
    return args.key or path_for().with_name("real_key.json" if args.kind == "real" else "testnet_key.json")


def practice():
    """The files of the paper account and of the test orders, which decide about real money."""
    return (Path(os.environ.get("CRASH_BUYER_PAPER_FILE") or path_for()),
            Path(os.environ.get("CRASH_BUYER_TEST_FILE") or Path(config.DB_PATH).with_suffix(ACCOUNTS["test"])))


def exchange(args, account_and_key, alarm=None):
    """The exchange that goes with this key, if the key is what it should be."""
    from src.trading.hyperliquid_account import Lost   # Paper trading must do without the signing packages
    from src.trading.real_money import RealMoney
    from src.trading.testnet import Testnet

    try:
        venue = (RealMoney(*account_and_key, *practice(), alarm) if args.kind == "real" else Testnet(*account_and_key))
        venue.check_key()
    except Lost as exc:
        raise SystemExit(f"The key could not be checked: {exc}") from None
    except ValueError as exc:
        raise SystemExit(f"This key cannot be used: {exc}") from None
    return venue


def saved_key(args):
    from src.trading.hyperliquid_account import load_key

    path = key_file(args)
    if not path.exists():
        raise SystemExit(f"no key at {path}; run: python -m scripts.crash_buyer {args.kind}-setup")
    try:
        return load_key(path)
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"cannot use {path}: {exc}") from None


def run(args) -> int:
    balance = args.balance or (TEST_BALANCE if args.kind == "test" else config.CRASH_BUYER_BALANCE)
    least = TEST_BALANCE if args.kind == "test" else MIN_BALANCE
    if balance < least:
        raise SystemExit(f"--balance must be at least {least:,.0f}, or buys fall below Hyperliquid's $10 minimum")
    if args.kind == "real":   # Only real-setup makes an account, with its owner there
        try:
            status(account_file(args))
        except (sqlite3.Error, TypeError) as exc:
            raise SystemExit(f"no account with real money at {account_file(args)} ({exc}); run: python -m scripts.crash_buyer real-setup") from None
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stop = threading.Event()
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: stop.set())
    if args.kind == "paper":
        buyer = CrashBuyer(account_file(args), balance)
    else:
        from src.trading.crash_orders import OrderBuyer

        venue = exchange(args, saved_key(args), crash_alarm.file_for(account_file(args)))
        buyer = OrderBuyer(account_file(args), venue, balance)
    logger.info("Crash buyer started in %s mode. Account file: %s", buyer.money, buyer.path)
    shared, told = os.environ.get("CRASH_BUYER_STATUS_DIR"), 0.0
    while not stop.wait(TICK_S):
        try:
            buyer.tick()
        except Exception:
            logger.exception("Crash buyer: this check failed; trying again")
        if shared and time.monotonic() - told >= crash_report.EVERY_S:
            told = time.monotonic()
            try:
                crash_report.write(Path(shared) / f"{args.kind}.json", report(args))
            except Exception as exc:   # The dashboard only looks on
                logger.warning("The dashboard cannot be told how it goes: %s", exc)
    return 0


def setup(args) -> int:
    """Ask for a key, check it and save it."""
    account = input(f"Address of your {'Hyperliquid' if args.kind == 'real' else 'test-network'} account (0x...): ").strip()
    key = getpass.getpass("Private key of the API wallet made for it (stays hidden): ").strip()
    exchange(args, (account, key))
    path = key_file(args)
    path.parent.mkdir(parents=True, exist_ok=True)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as out:
        os.fchmod(out.fileno(), 0o600)   # Also when an older file had other rights
        json.dump({"account": account, "key": key}, out)
    print(f"The key works{'' if args.kind == 'real' else ', and only on the test network'}. "
          f"Saved in {path}, readable by this user only.")
    return 0


def try_out(args, venue, **how) -> bool:
    from src.trading.crash_orders import drill
    from src.trading.hyperliquid_account import Lost

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    path = path_for().with_name(f"drill-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}.sqlite3")
    try:
        return drill(venue, path, wait=time.sleep, **how)
    except (Lost, ValueError) as exc:
        raise SystemExit(f"The drill stopped: {exc}") from exc


def test_drill(args) -> int:
    return 0 if try_out(args, exchange(args, saved_key(args)), coins=args.coins) else 1


def real_check(args) -> int:
    why = missing(*practice())
    print("Real money stays locked:" if why else "The lock of real money is open.", *(f"  - {reason}" for reason in why), sep="\n")
    return 1 if why else 0


def real_setup(args) -> int:
    """From the open lock to an account that trades: the key, the amount, its owner's word, and one small trade."""
    from src.trading.crash_orders import OrderBuyer
    from src.trading.hyperliquid_account import Lost

    path = account_file(args)
    new = not path.exists() or path.stat().st_size == 0   # A running bot leaves an empty file when its account is deleted
    if new and missing(*practice()):
        return real_check(args)
    if not key_file(args).exists():
        setup(args)
    venue = exchange(args, saved_key(args))
    if not new:
        print("The account goes on as before.")
        return 0
    print("Looking at the account...")
    try:
        there, isolated = venue.dollars(), venue.isolated()
    except Lost as exc:
        raise SystemExit(f"Could not look at the account: {exc}. Try again in a minute.") from None
    print(f"In this account ${there:,.2f} can trade.")
    if there * 2 < MIN_BALANCE:
        raise SystemExit(f"It needs ${MIN_BALANCE / 2:,.0f} at least. If your money is there but under Spot, transfer it to Perps first.")
    if isolated:
        raise SystemExit(f"These coins are set to isolated margin: {', '.join(isolated)}. A crash could then close them before they recover.\n"
                         "Open each of them on Hyperliquid's website, switch Isolated to Cross, and run this again.")
    print("The crash buyer puts 2.5% of an amount in each coin, and never holds more than half of that amount.\n"
          "If you keep money elsewhere too, the amount can be up to twice what is in the account.")
    typed = input(f"Which amount, from {MIN_BALANCE:,.0f} to {there * 2:,.0f} dollars? ").strip()
    try:
        amount = float(typed.replace(",", "").lstrip("$"))
    except ValueError:
        amount = 0.0
    if not MIN_BALANCE <= amount <= there * 2:
        raise SystemExit("That is not an amount in this range.")
    print(f"\nThis is REAL MONEY. By itself it will buy in crashes, for up to ${amount / 2:,.0f} at once.\n"
          "  - In the tests, 18 of 100 one-year accounts lost money, and the worst lost 18%. The server's cost comes on top.\n"
          f"  - When ${amount * STOP_AT:,.0f} is lost, it sells everything and stops for good. In a fast crash it can lose more.\n"
          f"First it buys about ${int(FIRST_TRADE)} of Bitcoin and sells it again, to see that everything works.")
    if input("Type REAL MONEY to go on: ").strip() != "REAL MONEY":
        raise SystemExit("Nothing was bought.")
    if not try_out(args, venue, coins=1, dollars=FIRST_TRADE):
        raise SystemExit("The first trade did not go as it should. The reason is above.")
    OrderBuyer(path, venue, amount)
    print("The account is ready.")
    return 0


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


def report(args) -> dict:
    path = account_file(args)
    lock = {"paper": lambda: missing(path), "test": lambda: None,
            "real": lambda: missing(*practice(), crash_alarm.file_for(path))}[args.kind]()
    return crash_report.about(path, int(time.time() * 1000), lock)


def show(args) -> int:
    path = account_file(args)
    if not path.exists():
        raise SystemExit(f"no account at {path}; the bot creates it when it runs")
    s = report(args)
    title = "Paper" if s["orders"] is None else "Real-money" if args.kind == "real" else "Test-network"
    print(f"{title} account: ${s['value']:,.2f} from ${s['start']:,.2f} since "
          f"{_day(s['started_ms'])[:10]} ({s['value'] / s['start'] - 1:+.1%}), lowest {s['lowest'] / s['start'] - 1:+.1%}")
    if not s["running"]:
        print("NOT RUNNING: " + (f"last price check {_day(s['seen_ms'])} UTC" if s["seen_ms"] else "no price check yet"))
    if s["stopped_ms"]:
        print(f"Stopped for good on {_day(s['stopped_ms'])} UTC, by the loss limit or the close command")
    if s["late"]:
        print(f"LATE: it could not sell {', '.join(s['late'])} in time, and keeps trying")
    if s["btc_dip"] is not None and s["btc_needs"] is not None:
        print(f"Bitcoin is {s['btc_dip']:+.2%} from its hourly average; buying starts at {s['btc_needs']:+.2%}")
    else:
        print("Not ready to buy: it has too little price history yet")
    print({"on": "Email alarm: on", "off": f"Email alarm: off. How to set it up: {crash_alarm.GUIDE}",
           "broken": f"Email alarm: NOT WORKING since {_day(s['alarm_ms'] or 0)} UTC. What to do: {crash_alarm.GUIDE}"}[s["alarm"]])
    print(f"{s['closed']} finished trades on {s['crash_days']} crash days, {s['open']} open")
    if s["orders"]:
        print("Orders: " + ", ".join(f"{s['orders'].get(state, 0)} {words}" for state, words in (
            ("done", "traded"), ("refused", "traded nothing"), ("sent", "waiting for an answer"))))
    if s["refused"]:
        print(f"The last one that traded nothing: {s['refused']['coin']}, {_day(s['refused']['at_ms'])}, {s['refused']['note']}")
    if s["closed"]:
        print(f"Won {s['won'] / s['closed']:.0%}, average {s['average']:+.2%} a trade after costs")
    if title == "Test-network":
        print("Prices there are not real, so only the orders matter, not the result")
    elif s["book_cost"] is not None:
        print(f"Order books cost {s['book_cost']:.2%} per side; the test assumed 0.15%")
    if title == "Paper":
        print("Real money: " + (f"locked, because {'; '.join(s['lock'])}" if s["lock"] else
                                f"this account has shown enough. How to go on: {GUIDE}"))
    elif title == "Real-money" and s["lock"]:
        print(f"Buying is LOCKED, because {'; '.join(s['lock'])}")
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
    kind = shared.add_mutually_exclusive_group()
    kind.add_argument("--test-orders", dest="kind", action="store_const", const="test", default="paper",
                      help="play money on Hyperliquid's test network")
    kind.add_argument("--real-orders", dest="kind", action="store_const", const="real", default="paper",
                      help="real money, once its lock is open")
    key = argparse.ArgumentParser(add_help=False)
    key.add_argument("--key", type=Path, help="where the key of the API wallet is kept")
    start = commands.add_parser("run", parents=[shared, key], help="watch prices and trade until stopped")
    start.add_argument("--balance", type=float, help="for a new account file")
    start.set_defaults(action=run)
    look = commands.add_parser("status", parents=[shared], help="results so far")
    look.add_argument("--last", type=int, default=20, help="how many trades to list")
    look.set_defaults(action=show)
    commands.add_parser("alarm", parents=[shared], help="set up an email for when it stops").set_defaults(action=alarm)
    commands.add_parser("close", parents=[shared], help="sell everything and stop for good").set_defaults(action=close)
    commands.add_parser("test-setup", parents=[key], help="save a test-network key").set_defaults(action=setup, kind="test")
    test = commands.add_parser("test-drill", parents=[key], help="buy, restart, sell and compare, in about a minute")
    test.add_argument("--coins", type=int, default=6)
    test.set_defaults(action=test_drill, kind="test")
    commands.add_parser("real-check", help="what the lock of real money still waits for").set_defaults(action=real_check)
    commands.add_parser("real-setup", parents=[key], help="start an account with real money, once the lock is open"
                        ).set_defaults(action=real_setup, kind="real", file=None)
    args = parser.parse_args(argv)
    return args.action(args)


if __name__ == "__main__":
    raise SystemExit(main())
