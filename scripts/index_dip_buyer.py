#!/usr/bin/env python3
"""See how the index dip buyer is doing.  Paper money only.

    python -m scripts.index_dip_buyer status
    python -m scripts.index_dip_buyer check     # Put its rules through the strategy check, on prices since 2003
    python -m scripts.index_dip_buyer close     # Sell everything and stop for good
    python -m scripts.index_dip_buyer run       # Run it without the main bot

The main bot runs it in the background.  See docs/index-dip-buyer.md.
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
from src.trading.index_dip_buyer import GAP_MS, MAX_FEE, IndexDipBuyer, path_for, status  # noqa: E402

logger = logging.getLogger("index_dip_buyer")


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
    buyer = IndexDipBuyer(args.file or path_for(), config.INDEX_DIP_BUYER_BALANCE)
    logger.info("Index dip buyer started on paper. Account file: %s", buyer.path)
    while not stop.wait(5):
        try:
            buyer.tick()
        except Exception:
            logger.exception("Index dip buyer: this look failed; trying again")
    return 0


def close(args) -> int:
    with closing(sqlite3.connect(account_file(args), timeout=10)) as db, db:
        db.execute("UPDATE account SET stopped_ms = COALESCE(stopped_ms, ?)", (int(time.time() * 1000),))
        seen = db.execute("SELECT seen_ms FROM account").fetchone()[0]
    print("It buys nothing more, and sells everything " + (
        "within a minute or two." if time.time() * 1000 - seen < GAP_MS else "when it runs again. It is NOT RUNNING now."))
    return 0


def check(args) -> int:
    from src.backtest import index_dip_check as judge

    print("Loading daily prices from Yahoo Finance, then comparing with random trades. This takes a minute or two.\n")
    report = judge.judge(judge.download())
    for name, period in (("selection", f"{report['from']} to {report['split']}"), ("holdout", f"{report['split']} to {report['to']}"),
                         ("holdout_at_double_costs", "the same at double costs")):
        r = report[name]
        print(f"{period:<26}{r['return_pct']:>+8.1f}%  largest fall {r['max_drawdown_pct']:.1f}%, {r['trades']:,} trades, "
              f"{r['win_rate']:.0%} won, {r['net_bps'] / 100:+.3f}% each")
    print("\nYear by year: " + ", ".join(f"{year} {gain:+.1%}" for year, gain in report["years"].items()))
    for kind, words in (("flipped", "in random directions"), ("shifted", "on random dates")):
        copies = report["random_copies"][kind]
        print(f"The same trades {words}: {copies['runs'] - copies['beaten']} of {copies['runs']:,} did as well")
    print("\nPASS" if report["passed"] else "\nFAIL: " + "; ".join(report["failures"]))
    return 0 if report["passed"] else 1


def _time(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M")


def show(args) -> int:
    s = status(account_file(args))
    print(f"Paper account: ${s['value']:,.2f} from ${s['start']:,.2f} since {_time(s['started_ms'])[:10]} "
          f"({s['value'] / s['start'] - 1:+.1%}), lowest {s['lowest'] / s['start'] - 1:+.1%}")
    if s["state"] == "not running":
        print("NOT RUNNING: " + (f"last look {_time(s['seen_ms'])} UTC" if s["seen_ms"] else "no look yet"))
    if s["state"] == "stuck":
        print("NO CLOSING PRICES: the exchange did not send those of the last session, and it keeps asking")
    if s["stopped_ms"]:
        print(f"Stopped for good on {_time(s['stopped_ms'])} UTC, by the loss limit or the close command")
    else:
        print(f"Next decision: {_time(s['next_ms'])} UTC, when the US stock market closes")
    for m in s["markets"]:
        if m["day"] is None:
            print(f"  {m['market']:<11} no prices yet")
            continue
        fee = f"fee {m['fee']:.3%}" + (f", TOO HIGH TO BUY (limit {MAX_FEE:.3%})" if m["fee"] > MAX_FEE else "")
        facts = [f"closed at {m['close']:g} on {m['day']}"]
        facts += [f"at {m['place']:.0%} of the day's range"] if m["place"] is not None else []
        facts += [f"RSI {m['rsi']:.0f}"] if m["rsi"] is not None else []
        facts += [f"{m['close'] / m['slow'] - 1:+.1%} from the 200-day average"] if m["slow"] else []
        print(f"  {m['market']:<11} {', '.join(facts)}; {fee}. {' and '.join(m['holds']) or 'No rule'} says hold")
    if s["closed"]:
        print(f"Finished trades: {s['closed']}, {s['won'] / s['closed']:.0%} won, {s['average']:+.2%} on average")
    for t in s["trades"][-args.last:]:
        end = (f"sold {_time(t['closed_ms'])} at {t['exit']:g}, ${t['net']:+.2f}" if t["closed_ms"]
               else f"held until {t['until']}")
        print(f"  {_time(t['opened_ms'])}  ${t['quantity'] * t['entry']:,.0f} of the {t['market']} at {t['entry']:g} ({t['why']}), {end}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, action, words in (("status", show, "results so far"), ("check", check, "put its rules through the strategy check"),
                                ("run", run, "run without the main bot"), ("close", close, "sell everything and stop for good")):
        command = commands.add_parser(name, help=words)
        if action is not check:
            command.add_argument("--file", type=Path, help="the account file")
        if action is show:
            command.add_argument("--last", type=int, default=20, help="how many trades to list")
        command.set_defaults(action=action)
    args = parser.parse_args(argv)
    return args.action(args)


if __name__ == "__main__":
    raise SystemExit(main())
