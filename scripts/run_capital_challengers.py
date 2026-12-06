#!/usr/bin/env python3
"""Run fixed, historical capital comparisons without an execution path."""

import argparse
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import sys
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.capital_challenger_sources import (  # noqa: E402
    Client, StockHistory, funding_values, paper_receipts, proxy_funding_values, quote_frames, spot_series, timestamp,
)
from scripts.run_stock_orb_replay import publish  # noqa: E402
from src.backtest.capital_crypto import HOUR, btc_comparisons, dislocation, motion_comparison  # noqa: E402
from src.backtest.capital_shadow_book import SLEEVE, STRESS_BPS  # noqa: E402
from src.backtest.capital_stock import relative_strength, spy_recovery  # noqa: E402


RULE = "capital_challengers_historical_v3"
FILES = (
    "scripts/run_capital_challengers.py",
    "scripts/capital_challenger_sources.py",
    "src/backtest/capital_crypto.py",
    "src/backtest/capital_stock.py",
    "src/backtest/capital_shadow_book.py",
    "src/learning/btc_short_challenger.py",
    "src/learning/strategy_evidence.py",
    "src/trading/paper_funding.py",
)


def fingerprint():
    return {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}


def day_ms(day):
    return timestamp(f"{day}T00:00:00+00:00")


def safe_result(name, evaluate):
    try:
        return evaluate()
    except HTTPError as exc:
        return {"state": "data_unavailable", "source": name, "failure": f"HTTP {exc.code}"}
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        # Reports may be shared: never include provider response details or headers.
        return {"state": "data_unavailable", "source": name, "failure": type(exc).__name__}


def run(args):
    now = datetime.now(UTC)
    if not 7 <= (args.crypto_end - args.crypto_start).days <= 31:
        raise ValueError("crypto comparison needs a bounded 7-31 day window")
    if not 60 <= (args.stock_end - args.stock_start).days <= 375:
        raise ValueError("stock comparison needs a bounded 60-375 day window")
    if max(args.crypto_end, args.stock_end) > now.date():
        raise ValueError("end dates are exclusive; no current incomplete day")
    out = args.out.resolve(strict=True)
    paths = (out / "protocol.json", out / "results.json")
    if any(p.exists() for p in paths):
        raise FileExistsError("use a new private run directory; never overwrite a completed trial")
    start, end = map(day_ms, (args.crypto_start, args.crypto_end))
    manifest = {
        "rule": RULE, "registered_utc": now.isoformat(), "classification": "historical_exploratory",
        "crypto": [str(args.crypto_start), str(args.crypto_end)], "stocks": [str(args.stock_start), str(args.stock_end)],
        "window_end_exclusive": True, "cash_and_equal_notional_sleeves": SLEEVE,
        "additional_round_trip_stress_bps": STRESS_BPS, "source_sha256": fingerprint(),
        "live_approval": False, "paper_approval": False,
    }
    with paths[0].open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, sort_keys=True)
    client = Client()

    def btc_data():
        return (quote_frames(args.quotes_db, start - 4 * HOUR, end),
                funding_values(args.funding_db, start, end),
                paper_receipts(args.paper_db, start, end))

    print("Reading BTC point-in-time quotes, funding and paper provenance", flush=True)
    data = safe_result("VPS research ledgers", btc_data)
    sensitivity = None
    if isinstance(data, dict):
        btc, basis = data, data
    else:
        frames, funding, (cohorts, signals, oi, integrity) = data

        def btc_scores(costs):
            result = []
            for (instance, version), receipts in sorted(cohorts.items()):
                entry, exit_ = btc_comparisons(frames, costs, receipts, start, end, signals)
                result.append({"instance": instance, "version": version, "verified_entries": len(receipts),
                               "entry_comparison": entry, "exit_comparison": exit_})
            return result

        btc = {"quotes": len(frames.times), "funding_hours": len(funding), "open_interest_rows": len(oi.times),
               "integrity": integrity, "cohorts": btc_scores(funding)}

        def spot_inputs():
            return tuple(spot_series(client, venue, start - HOUR, end) for venue in (0, 1))

        print("Reading independent Coinbase and Bitstamp spot history", flush=True)
        spot = safe_result("two public spot feeds", spot_inputs)
        if isinstance(spot, dict):
            basis = spot
        else:
            a, b = spot
            basis = {**dislocation(frames, a, b, oi, funding, start, end),
                     "spot_bar_counts": {"coinbase": len(a), "bitstamp": len(b)},
                     "continuation": motion_comparison(frames, a, b, oi, funding, start, end, continuation=True)}

            def estimate():
                costs = proxy_funding_values(client, start, end, funding, a, b)
                return {"classification": "published_rate_two_spot_price_proxy_not_venue_oracle",
                        "exact_hours": len(funding), "proxy_hours": len(costs) - len(funding),
                        "btc_cohorts": btc_scores(costs),
                        "basis": dislocation(frames, a, b, oi, costs, start, end),
                        "continuation": motion_comparison(frames, a, b, oi, costs, start, end, continuation=True)}

            sensitivity = safe_result("public Hyperliquid funding history", estimate)

    def stocks_test():
        if os.getenv("STOCK_PAPER_SEND_ORDERS") != "false":
            raise ValueError("read-only paper credentials are required")
        feed = StockHistory(client, os.getenv("STOCK_PAPER_KEY"), os.getenv("STOCK_PAPER_SECRET"))
        sessions = feed.sessions(args.stock_start - timedelta(days=14), args.stock_end)
        start_day, end_day = args.stock_start.isoformat(), args.stock_end.isoformat()
        return {**relative_strength(sessions, feed.quote, start_day, end_day),
                "spy_recovery": spy_recovery(sessions, feed.quote, start_day, end_day)}

    print("Reading Alpaca equity bars and next-session SIP quote windows", flush=True)
    stocks = safe_result("Alpaca read-only stock data", stocks_test)
    # Dataclass traces are included so individual opportunity decisions can be audited.
    result = json.loads(json.dumps({"protocol": manifest, "btc": btc, "basis": basis, "stocks": stocks,
                                    "funding_sensitivity": sensitivity},
                                   default=asdict, allow_nan=False))
    publish(paths[1], result)
    print(paths[1], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paper-db", type=Path, default=Path("/srv/hyperliquid-bot/paper/bot.db"))
    p.add_argument("--quotes-db", type=Path, default=Path("/var/lib/hyperliquid-absorption/data/flow.sqlite3"))
    p.add_argument("--funding-db", type=Path, default=Path("/srv/hyperliquid-bot/paper/bot.funding.sqlite3"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--crypto-start", type=date.fromisoformat, required=True)
    p.add_argument("--crypto-end", type=date.fromisoformat, required=True)
    p.add_argument("--stock-start", type=date.fromisoformat, required=True)
    p.add_argument("--stock-end", type=date.fromisoformat, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
