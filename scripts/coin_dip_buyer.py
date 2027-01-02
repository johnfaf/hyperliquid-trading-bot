#!/usr/bin/env python3
"""See how the coin dip buyer is doing.  Paper money only.

    python -m scripts.coin_dip_buyer status
    python -m scripts.coin_dip_buyer check     # Learn its table again from past prices, and test it
    python -m scripts.coin_dip_buyer close     # Sell everything and stop for good
    python -m scripts.coin_dip_buyer run       # Run it without the main bot

The main bot runs it in the background.  See docs/coin-dip-buyer.md.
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
from src.signals.moments import FILE, LEAST  # noqa: E402
from src.trading.coin_dip_buyer import GAP_MS, CoinDipBuyer, path_for, status  # noqa: E402

logger = logging.getLogger("coin_dip_buyer")
GROUPS = (-1, 0, .01, LEAST, 1)      # Of hours, by what the table said about them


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
    buyer = CoinDipBuyer(args.file or path_for(), config.COIN_DIP_BUYER_BALANCE)
    logger.info("Coin dip buyer started on paper. Account file: %s", buyer.path)
    while not stop.wait(5):
        try:
            buyer.tick()
        except Exception:
            logger.exception("Coin dip buyer: this look failed; trying again")
    return 0


def close(args) -> int:
    with closing(sqlite3.connect(account_file(args), timeout=10)) as db, db:
        db.execute("UPDATE account SET stopped_ms = COALESCE(stopped_ms, ?)", (int(time.time() * 1000),))
        seen = db.execute("SELECT seen_ms FROM account").fetchone()[0]
    print("It buys nothing more, and sells everything " + (
        "within a minute or two." if time.time() * 1000 - seen < GAP_MS else "when it runs again. It is NOT RUNNING now."))
    return 0


def check(args) -> int:
    from src.backtest import moment_study as study

    print(f"Loading hourly prices of every coin since 2020 into {args.folder}: about 600 MB, once.", flush=True)
    study.download(args.folder)
    prices = study.load(args.folder)
    found = study.hours(prices)
    said = study.walk_forward(found)
    known = (said == said).sum()
    print(f"\n{len(found['time']):,} hours of {len(set(found['coin'].tolist()))} coins. A table of the years before said for each hour since "
          f"{study._day(found['time'][said == said][0])[:4]} what a buy brings within a day, and it brought, after costs:")
    for low, high in zip(GROUPS, GROUPS[1:]):
        chosen = (said >= low) & (said < high)
        words = f"less than {high:.1%}" if low == -1 else f"{low:.1%} or more" if high == 1 else f"{low:.1%} to {high:.1%}"
        gains = found["long"][chosen]
        print(f"  said {words:<15}{len(gains) / known:>6.1%} of the hours: {gains.mean():+.2%} on average, {(gains > 0).mean():.0%} won")
    print("\nNow as an account, compared with random trades. This takes some minutes.", flush=True)
    passed = []
    for words, listed, start, split in (("Coins that Hyperliquid had", study.listed(), "2023-05-01", "2025-01-01"),
                                        ("All coins", None, "2021-01-01", "2024-01-01")):
        report = study.judge(prices, study.orders(found, said, listed), start, split)
        print(f"\n{words}")
        for name, period in (("selection", f"{start} to {split}"), ("holdout", f"since {split}"), ("holdout_at_double_costs", "the same at double costs")):
            r = report[name]
            print(f"{period:<26}{r['return_pct']:>+8.1f}%  largest fall {r['max_drawdown_pct']:.1f}%, {r['trades']:,} trades, "
                  f"{r['win_rate']:.0%} won, {r['net_bps'] / 100:+.2f}% each")
        print("Year by year: " + ", ".join(f"{year} {gain:+.1%}" for year, gain in report["years"].items()))
        for kind, how in (("flipped", "in random directions"), ("shifted", "on random dates")):
            copies = report["random_copies"][kind]
            print(f"The same trades {how}: {copies['runs'] - copies['beaten']} of {copies['runs']:,} did as well")
        print("PASS" if report["passed"] else "FAIL: " + "; ".join(report["failures"]))
        passed.append(report["passed"])
    if args.write:
        study.save(found, FILE)
        print(f"\nWrote the new table to {FILE}")
    return 0 if all(passed) else 1


def _time(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M")


def _where(at) -> str:
    return f"{at['week']:+.0%} in a week, {abs(at['distance']):.0%} {'below' if at['distance'] < 0 else 'above'} its average"


def show(args) -> int:
    s = status(account_file(args))
    print(f"Paper account: ${s['value']:,.2f} from ${s['start']:,.2f} since {_time(s['started_ms'])[:10]} "
          f"({s['value'] / s['start'] - 1:+.1%}), lowest {s['lowest'] / s['start'] - 1:+.1%}")
    if s["state"] == "not running":
        print("NOT RUNNING: " + (f"last look {_time(s['seen_ms'])} UTC" if s["seen_ms"] else "no look yet"))
    if s["state"] == "stuck":
        print("NO PRICES: the exchange did not send what it needs for its last decisions, and it keeps asking")
    if s["stopped_ms"]:
        print(f"Stopped for good on {_time(s['stopped_ms'])} UTC, by the loss limit or the close command")
    elif s["state"] == "starting":
        print("It is loading the prices of the last month. Its first decision follows within about an hour")
    else:
        print(f"Next decision: {_time(s['next_ms'])} UTC, as at every full hour")
    known = [coin for coin in s["coins"] if coin["expected"] is not None]
    if known:
        print(f"{sum(coin['expected'] >= LEAST for coin in known)} of {len(known)} coins at a good moment at {_time(s['decided_ms'])} UTC. "
              f"It buys when a day is expected to bring {LEAST:.1%}. The best:")
    for coin in known[:args.coins]:
        print(f"  {coin['coin']:<10} {coin['expected']:+.1%}  ({_where(coin)})")
    if s["closed"]:
        print(f"Finished trades: {s['closed']}, {s['won'] / s['closed']:.0%} won, {s['average']:+.2%} on average")
    for t in s["trades"][-args.last:]:
        end = (f"sold {_time(t['closed_ms'])} at {t['exit']:g}, ${t['net']:+.2f}" if t["closed_ms"] else f"held until {_time(t['due_ms'])}")
        print(f"  {_time(t['opened_ms'])}  ${t['quantity'] * t['entry']:,.0f} of {t['coin']} at {t['entry']:g} ({_where(t)}), {end}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, action, words in (("status", show, "results so far"), ("check", check, "learn its table again and test it"),
                                ("run", run, "run without the main bot"), ("close", close, "sell everything and stop for good")):
        command = commands.add_parser(name, help=words)
        if action is check:
            command.add_argument("--folder", type=Path, default=ROOT / "data/history/hourly", help="where to keep the past prices")
            command.add_argument("--write", action="store_true", help="also write the new table into the bot")
        else:
            command.add_argument("--file", type=Path, help="the account file")
        if action is show:
            command.add_argument("--last", type=int, default=20, help="how many trades to list")
            command.add_argument("--coins", type=int, default=5, help="how many coins to list")
        command.set_defaults(action=action)
    args = parser.parse_args(argv)
    return args.action(args)


if __name__ == "__main__":
    raise SystemExit(main())
