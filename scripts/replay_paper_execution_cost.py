"""Offline direct-strategy execution replay, restricted to pre-study paper candidates."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime
from math import ceil, isfinite
from pathlib import Path

from scripts.capital_challenger_sources import readonly
from src.backtest.btc_reclaim import Quote
from src.backtest.paper_execution_cost import BUDGET, DELAYS, FEE_BPS, HORIZON, HOUR, SLIPPAGE_BPS, replay
from src.learning.research_trials import canonical
from src.signals.flow_absorption import SLOT_MS

START = datetime(2026, 11, 17, tzinfo=UTC)
END = datetime(2026, 12, 7, 21, tzinfo=UTC)


def paper_entries(path):
    # No P&L, status, close, future best price, or subsequent strategy inputs.
    with closing(readonly(path)) as db:
        db.execute("BEGIN")
        rows = db.execute("""SELECT d.decision_id,d.created_at,d.coin,d.side,d.strategy_type,t.opened_at,
                   d.source_key,t.coin,t.side,json_extract(t.metadata,'$.decision_id'),
                   json_extract(t.metadata,'$.source'),json_extract(t.metadata,'$.strategy_type'),t.id
            FROM decision_snapshots d LEFT JOIN paper_trades t ON t.id=d.paper_trade_id AND json_valid(t.metadata)
            WHERE d.coin IN ('BTC','ETH') AND d.source='strategy' AND d.firewall_decision='approved'
              AND julianday(d.created_at)>=julianday(?) AND julianday(d.created_at)<julianday(?)
            ORDER BY julianday(d.created_at),d.decision_id LIMIT 5001""", (START.isoformat(), END.isoformat())).fetchall()
        if len(rows) > 5000:
            raise ValueError("candidate limit exceeded")
        eligible, excluded = [], Counter()
        for ident, at, coin, side, strategy, opened, key, symbol, direction, link, source, rule, trade_id in rows:
            if (not ident or not opened or not strategy or side not in ("long", "short")
                    or (key, coin, side, ident, "strategy", strategy) !=
                    (f"strategy:{strategy}", symbol, direction, link, source, rule)
                    or db.execute("SELECT count(*) FROM decision_snapshots WHERE paper_trade_id=?",
                                  (trade_id,)).fetchone()[0] != 1):
                excluded["unverified_link"] += 1
                continue
            try:
                decision, entry = datetime.fromisoformat(at), datetime.fromisoformat(opened)
                if not START <= decision <= entry < END:
                    raise ValueError("inconsistent decision timestamp")
            except (ValueError, TypeError):
                excluded["invalid_time"] += 1
                continue
            stamp = ceil(entry.timestamp() * 1000)
            if stamp + HORIZON + 2 * SLOT_MS >= END.timestamp() * 1000:
                excluded["would_cross_cutoff"] += 1
                continue
            eligible.append({"coin": coin, "side": side, "strategy": strategy, "opened_ms": stamp})
    return eligible, dict(excluded)


def historical_funding(path):
    result = {"BTC": {}, "ETH": {}}
    with closing(readonly(path)) as db:
        for coin, hour, rate, px in db.execute("""SELECT r.coin,r.hour_ms,r.rate,o.price
            FROM paper_funding_rates r JOIN paper_oracle_samples o USING(coin,hour_ms)
            WHERE r.coin IN ('BTC','ETH') AND r.hour_ms>=? AND r.hour_ms<? AND r.conflicted=0
              AND r.published_ms BETWEEN r.hour_ms AND r.hour_ms+30000
              AND r.received_ms>=r.published_ms AND r.received_ms<?
              AND o.received_ms<r.hour_ms AND o.received_ms>=r.hour_ms-120000""",
                                              (START.timestamp()*1000, END.timestamp()*1000, END.timestamp()*1000)):
            if hour % HOUR == 0 and isfinite(rate) and abs(rate) <= .10 and isfinite(px) and px > 0:
                result[coin][hour] = rate * px
    return result


def build(paper, quotes, funding):
    entries, excluded = paper_entries(paper)
    funds = historical_funding(funding)
    with closing(readonly(quotes)) as db:
        db.execute("BEGIN")

        def book(coin, at):
            if not START.timestamp()*1000 <= at < END.timestamp()*1000:
                raise ValueError("quote outside historical study")
            row = db.execute("""SELECT at,session,bid,ask,bid_usd,ask_usd,book_venue_ms,book_received_ms
                FROM frames WHERE coin=? AND at=? AND state='ready'""", (coin, at)).fetchone()
            return Quote(*row) if row and None not in row else None

        result = replay(entries, book, funds)
    return {"study": "pre-study-paper-execution-v1", "start": START.isoformat(), "exclusive_end": END.isoformat(),
            "budget_usd": BUDGET, "slippage_bps_per_leg": SLIPPAGE_BPS, "fee_bps_per_leg": FEE_BPS,
            "delays_ms": DELAYS, "horizon_ms": HORIZON, "excluded": excluded, **result}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("paper", "quotes", "funding", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    data = build(args.paper, args.quotes, args.funding)
    with args.out.open("x", encoding="ascii") as f:
        f.write(canonical(data) + "\n")
    print(canonical({k: v for k, v in data.items() if k != "events"}))
