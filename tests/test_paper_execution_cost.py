from contextlib import closing
from dataclasses import replace
import json
import sqlite3

import pytest

from scripts.replay_paper_execution_cost import END, START, paper_entries
from src.backtest.btc_reclaim import Quote
from src.backtest.paper_execution_cost import HORIZON, HOUR, SLOT_MS, after, price, replay


def book(at, mid):
    return Quote(at, "sess", mid - .01, mid + .01, 1000, 1000, at - 1000, at - 800)


def test_no_lookahead_or_skipping_shallow_quotes():
    t = HOUR + SLOT_MS - 500
    first = book(HOUR + SLOT_MS, 100)
    second = replace(book(HOUR + 2 * SLOT_MS, 101), bid_usd=1.)
    quotes = {first.at: first, second.at: second}
    assert after(quotes.get, t) == second
    assert after(quotes.get, second.at) is None
    assert price(second, book(HOUR + HORIZON, 101), -1, {})["state"] == "missed_entry_depth"


@pytest.mark.parametrize("sign", (-1, 1))
def test_cost_components_reconstruct_signed_fills(sign):
    a, b = book(HOUR - 20000, 100), book(HOUR + HORIZON, 102)
    assert price(a, b, sign, {})["state"] == "missing_funding"
    out = price(a, b, sign, {HOUR: .1})
    start, close = (a.ask, b.bid) if sign > 0 else (a.bid, b.ask)
    qty = 75 / (start * 1.0004 * 1.00045)
    for name, impact in (("stress", .0004), ("base", .0001)):
        x, y = start * (1 + sign * impact), close * (1 - sign * impact)
        assert out[name]["net"] == pytest.approx(qty * (sign * (y - x - .1) - .00045 * (x + y)))
    assert out["stress"]["net"] < out["base"]["net"]
    assert price(a, book(HOUR, 101), sign, {HOUR: 0})["state"] == "ambiguous_funding_boundary"


def test_shared_exit_and_paired_denominator():
    t = HOUR + 4000
    entries = [{"side": "long", "coin": c, "strategy": "direct", "opened_ms": t} for c in ("BTC", "ETH")]
    def lookup(coin, at):
        if coin == "ETH" and t + 60000 < at < t + HORIZON:
            return None
        return book(at, 100 + (at - t) / 1e6)
    r = replay(entries, lookup, {"BTC": {}, "ETH": {}})
    assert r["events"][0]["immediate"]["exit_ms"] == r["events"][0]["wait_60s"]["exit_ms"]
    assert r["all"]["matched"] == 1
    assert r["all"]["coverage"]["wait_60s"] == {"missing_entry": 1, "priced": 1}
    assert r["by_group"]["ETH:direct:long"]["matched_usd"]["base"]["immediate"] is None
    assert r["all"]["matched_usd"]["base"]["delayed_minus_immediate"] < 0


def test_unlinked_reused_and_forward_entries_not_replayed(tmp_path):
    ledger = tmp_path / "paper.db"
    with closing(sqlite3.connect(ledger)) as db, db:
        db.executescript("""CREATE TABLE decision_snapshots(decision_id,created_at,coin,side,strategy_type,
                           source_key,paper_trade_id,source,firewall_decision);
                          CREATE TABLE paper_trades(id, opened_at, metadata, coin, side);""")
        for ident, when in enumerate((START, START, START, END, END), 1):
            linked = 2 if ident == 3 else ident
            db.execute("INSERT INTO decision_snapshots VALUES (?,?,'BTC','short','s','strategy:s',?,'strategy','approved')",
                       (ident, when.isoformat(), linked))
            db.execute("INSERT INTO paper_trades VALUES (?,?,?,'BTC','short')",
                       (ident, when.isoformat(), json.dumps({"source": "strategy", "strategy_type": "s", "decision_id": ident})))
        db.execute("INSERT INTO decision_snapshots VALUES (6,?,'BTC','short','s','strategy:s',7,'strategy','approved')",
                   (START.isoformat(),))
    rows, reasons = paper_entries(ledger)
    assert len(rows) == 1 and reasons == {"unverified_link": 3}
