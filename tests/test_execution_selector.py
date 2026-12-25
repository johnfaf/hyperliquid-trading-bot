"""Causal training, passive fill accounting and independently registered forward replay."""
from contextlib import closing
from hashlib import sha256
import json
import sqlite3

import pytest

from scripts import run_execution_selector as watch
from scripts import run_market_selector as ledger
from scripts.replay_shared_sma import END, FEE, HOUR, MAKE, STEP, simulate
from src.backtest.execution_selector import CEILING, RECENT, select, train
from src.backtest.lower_turnover import Candle
from src.backtest.market_selector import COINS, observe

FLAT = Candle(100, 100, 100, 100)


def replay(first, second=FLAT, side=1, depth=1):
    prices = {"SOL": {-STEP: FLAT, 0: first, STEP: second}}
    return simulate(prices, {}, {0: [("SOL", side)]}, 0, 2*STEP, "scaled", maker_depth=depth)


@pytest.mark.parametrize("side", [1, -1])
def test_passive_fill_stop_first_and_never_bank_prefill_target(side):
    row, (trade,) = replay(Candle(100, 110, 90, 100), side=side)
    assert row["maker_fills"] == 1 and trade["reason"] == "stop"
    assert trade["price"] == 100 - side * .005
    assert trade["fees"] == pytest.approx(trade["qty"] * (MAKE * trade["price"] + FEE * trade["exit"]))
    assert row["net"] == pytest.approx(trade["gross"] - trade["fees"])
    bar = Candle(100, 110, 99, 100) if side == 1 else Candle(100, 101, 90, 100)
    _, (trade,) = replay(bar, side=side)
    assert trade["reason"] == "window_end"


def test_only_trade_through_counts_and_chase_guard_on_both_fallbacks():
    shallow = Candle(100, 100, 99.96, 100)
    assert replay(shallow)[0]["maker_fills"] == 1
    row, (trade,) = replay(shallow, depth=5)
    assert row["attempts"] == {"expired": 1}
    assert trade["signal_at"] == 0 and trade["at"] == STEP
    assert trade["fees"] == pytest.approx(FEE * trade["qty"] * (trade["price"] + trade["exit"]))
    rejected = Candle(99.95, 100, 99, 99.95)
    assert replay(rejected)[1][0]["posted"] == "rejected"
    for a, b in [(FLAT, Candle(101, 101, 101, 101)), (Candle(99, 99, 99, 99), FLAT)]:
        row, trades = replay(a, b)
        assert not trades and row["attempts"]["chase_skip"] == row["skipped"] == 1
    with pytest.raises(ValueError, match="depth"):
        replay(FLAT, depth=-1)


def test_shared_cash_and_deferred_order_do_not_double_spend():
    prices = {c: {-STEP: FLAT, 0: FLAT, STEP: FLAT} for c in COINS}
    prices["BTC"] = {u: Candle(80000, 80000, 80000, 80000) for u in prices["BTC"]}
    prices["SOL"][0] = Candle(100, 101, 99, 100)
    signals = {0: [(c, 1.) for c in COINS], STEP: [("ETH", -1.)]}
    row, trades = simulate(prices, {}, signals, 0, 2*STEP, "adaptive", maker_depth=1)
    assert len(trades) == 3 and 4300 < row["high_used"] <= 4400
    assert all(t["signal_at"] == 0 and "side" not in t for t in trades)
    assert row["attempts"] == dict(filled=1, expired=2)
    assert row["cash"] == pytest.approx(10000 + sum(t["net"] for t in trades))


def sample(c, n, score=50):
    return [dict(coin=c, at=END-(i+2)*HOUR, end=END-(i+1)*HOUR,
                 key="uptrend:breakout", net_bps=score) for i in range(n)]


def test_coin_isolation_no_pooled_fallback_and_recent_only():
    row = dict(observe(list(range(100, 149)), END), factor=1.)
    records = sample("BTC", 90) + sample("ETH", 12) + sample("SOL", 11)
    trained = train(records, END)
    future = dict(records[0], end=END, net_bps=-1e6)
    assert train([future] + records, END) == trained
    assert select(row, "BTC", trained)["fraction"] == 1.
    eth = select(row, "ETH", trained)
    assert eth["pooled"] == eth["extra"] == "breakout" and eth["local"] is None
    assert eth["fraction"] * CEILING == pytest.approx(375.)
    assert select(row, "SOL", trained)["fraction"] == 0
    assert not select(row, "SOL", train(records + [dict(records[0], coin="SOL", at=END-RECENT-1)], END))["extra"]
    with pytest.raises(ValueError, match="future"):
        select(dict(row, at=END-HOUR), "BTC", trained)


def test_forward_frozen_choices_and_late_window(monkeypatch, tmp_path):
    start = END + HOUR
    seed = tmp_path / "source.json"
    seed.write_text(json.dumps(dict(records=sample("BTC", 90), cutoff=END)))
    monkeypatch.setattr(watch, "SEED", sha256(seed.read_bytes()).hexdigest())
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    (tmp_path / ".archive-sha256").write_text("f"*64)
    state = tmp_path / "isolated"
    monkeypatch.setattr(ledger, "now", lambda: start-1)
    assert not watch.run(state, "register", seed)["orders_enabled"]
    monkeypatch.setattr(ledger, "capture", lambda *a: list(range(100, 149)))
    monkeypatch.setattr(ledger, "now", lambda: start + 1000)
    for _ in range(2):
        assert watch.run(state, "tick")["captured"] == 1
    assert watch.run(state, "report")["latest"]["BTC"]["local"] == "breakout"
    monkeypatch.setattr(ledger, "now", lambda: start + HOUR + STEP)
    assert watch.run(state, "tick")["missed"] == 1
    end = start + ledger.DAY
    candles = {c: dict(bars=[dict(s=c, i="5m", t=u, T=u+STEP-1, o=100, h=101, l=98.8, c=100)
                             for u in range(start, end, STEP)],
                       rates={str(u): 0. for u in range(start, end, HOUR)}) for c in COINS}
    monkeypatch.setattr(ledger, "market", lambda t: candles)
    monkeypatch.setattr(ledger, "now", lambda: end + 3 * STEP)
    watch.run(state, "tick")
    report = watch.run(state, "report")
    assert report["missed"] == 24 and report["books"]["maker"]["maker_fills"] == 3
    assert report["books"]["coin"]["marked_open"] == 1
    with closing(sqlite3.connect(state / "records/ledger.sqlite")) as db:
        score = ledger.get(db, "score", end)
        assert not score["clean"] and len(score["missed"]) == 23 and score["records"] == []
        db.execute("UPDATE log SET payload='{}' WHERE kind='decision'")
        with pytest.raises(ValueError, match="changed"):
            watch.evaluate(db, start, end)
