"""Synthetic tests only. Never contact an exchange or open an existing ledger."""
from contextlib import closing
from hashlib import sha256
import json
import sqlite3
import sys
from types import SimpleNamespace

import pytest

from scripts import run_maker_allocation as watch
from scripts import run_market_selector as ledger
from scripts.check_maker_depth import compare, extract
from scripts.replay_maker_allocation import ARMS, Policy, evaluate_book
from scripts.replay_shared_sma import END, HOUR, STEP, simulate
from src.backtest import maker_depth
from src.backtest.lower_turnover import Candle
from src.backtest.maker_allocation import choose, pullback, train
from src.backtest.maker_depth import Sample
from src.backtest.market_selector import COINS, observe


def sample(market="trend", key="uptrend:breakout", score=20):
    return [dict(at=END-(i+2)*HOUR, end=END-(i+1)*HOUR, market=market, key=key,
                 coin="BTC", net_bps=score) for i in range(30)]


def test_market_labels_are_closed_not_shared_between_specialists():
    obs = observe(list(range(100, 149)), END)
    rows = sample() + sample("volatile", score=8) + sample("range", "sideways:sma", 12)
    models = train(rows, END)
    assert train(rows + [dict(rows[0], end=END, net_bps=1000)], END) == models
    assert choose(obs, models)["specialist"] == "breakout"
    assert choose(dict(obs, factor=.5), models)["specialist"] is None
    assert choose(dict(obs, cross=True, regime="sideways"), models)["specialist"] == "sma"
    with pytest.raises(ValueError, match="future"):
        choose(dict(obs, at=END-HOUR), models)


def test_timing_filter_cannot_peek_at_fill_bar():
    assert pullback("breakdown", 100, 100.1)
    assert not pullback("breakout", 100, 100.1)
    assert not pullback("sma", 100, 99)
    bar = Candle(100, 101, 99, 99.9)
    prices = {"SOL": {t: bar for t in range(0, HOUR, STEP)}}
    decisions = {(0, "SOL"): (dict(price=100., factor=1., regime="uptrend"),
                               dict(pooled="breakout", market="trend"))}
    for n in (1, 3, 6):
        spec = Policy("risk_target", n, retrace=True)
        row, (trade,) = evaluate_book(prices, {}, decisions, 0, HOUR, spec)
        assert trade["decision_at"] == 0 and trade["at"] == STEP*n
        assert row["retrace_rejections"] == 0
        prices["SOL"][STEP*n-STEP] = Candle(100, 101, 99, 100)
        assert evaluate_book(prices, {}, decisions, 0, HOUR, spec)[0]["retrace_rejections"] == 1
        prices["SOL"][STEP*n-STEP] = bar


def test_drawdown_throttle_uses_prior_marks_and_no_borrowing():
    flat = Candle(1000, 1000, 1000, 1000)
    loss = Candle(1000, 1000, 960, 990)
    prices = {c: {t: loss for t in range(0, 6*STEP, STEP)} for c in COINS}
    signals = {t: [(c, 1.) for c in COINS] for t in range(0, 6*STEP, STEP)}
    row, trace = simulate(prices, {}, signals, 0, 6*STEP, "risk_target")
    assert row["high_used"] <= 20000/3 + .00001
    assert trace[-1]["qty"] < trace[0]["qty"]
    for c in COINS:
        prices[c][0] = flat
    _, changed = simulate(prices, {}, signals, 0, 6*STEP, "risk_target")
    assert changed[0]["qty"] == trace[0]["qty"]


def quote(t):
    return dict(channel="l2Book", data=dict(coin="BTC", time=t,
                levels=[[dict(px=100-i, sz=10) for i in range(5)], [dict(px=101+i, sz=10) for i in range(5)]]))


def test_probe_subscribes_only_to_fast_books_and_public_trades(monkeypatch):
    subscriptions = []
    socket = SimpleNamespace(settimeout=lambda _: None, close=lambda **kw: None,
                             send=lambda msg: subscriptions.append(json.loads(msg)["subscription"]))
    monkeypatch.setitem(sys.modules, "websocket", SimpleNamespace(create_connection=lambda *a, **kw: socket))
    stamps = iter([-1000, STEP+3000, STEP+3100])
    monkeypatch.setattr(maker_depth, "now", lambda: next(stamps))
    assert not maker_depth.capture(0)["orders_enabled"]
    assert len(subscriptions) == 6
    for coin in COINS:
        assert dict(type="l2Book", coin=coin, fast=True) in subscriptions
        assert dict(type="trades", coin=coin) in subscriptions


def test_depth_queue_deduplication_sides_and_missing_books():
    s = Sample(0)
    s.ingest(quote(-10), -10)
    for t in range(1000, STEP+1, 1000):
        s.ingest(quote(t), t)
        if t == 2000:
            event = dict(time=1990, tid=1, coin="BTC", side="A", px=100, sz=30)
            s.ingest(dict(channel="trades", data=[event, event, dict(event, tid=2, side="B", px=102, sz=40)]), t)
    with pytest.raises(ValueError, match="unfinished"):
        s.finish(STEP)
    report = s.finish(STEP+3000)["quotes"]
    assert report["SOL"]["status"] == "gap"
    assert report["BTC"]["bid"]["at_usd"] == 3000
    assert not report["BTC"]["bid"]["supported"] and report["BTC"]["ask"]["supported"]
    assert report["BTC"]["prints"] == 2
    s.ingest(quote(STEP+5000), STEP+5000)
    assert s.finish(STEP+5000)["quotes"]["BTC"]["status"] == "gap"


def test_archive_coverage_not_interpolated(tmp_path):
    path = tmp_path / "test.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE frames(coin,at,session,state,bid,ask,buy,sell)")
        db.executemany("INSERT INTO frames VALUES('BTC',?,'x','ready',100,101,1,1)",
                       [(t,) for t in range(STEP, 2*STEP+1, 5000)])
    samples = extract(path, 0, HOUR)
    assert len(samples) == 1
    bar = Candle(100, 102, 98, 100)
    assert len(compare(samples, {"BTC": {0: bar, STEP: bar}}, 0, HOUR)) == 2
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE frames SET session='y' WHERE at=?", (STEP,))
    assert not extract(path, 0, HOUR)


def test_isolated_stream_and_daily_books(tmp_path, monkeypatch):
    source = tmp_path / "seed.json"
    source.write_text(json.dumps(dict(records=sample(), cutoff=END)))
    monkeypatch.setattr(watch, "SEED", sha256(source.read_bytes()).hexdigest())
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    (tmp_path / ".archive-sha256").write_text("f"*64)
    state = tmp_path / "study"
    start = END+HOUR
    monkeypatch.setattr(ledger, "now", lambda: start-1)
    assert not watch.run(state, "register", source)["orders_enabled"]
    monkeypatch.setattr(ledger, "capture", lambda *a: list(range(100, 149)))
    monkeypatch.setattr(ledger, "now", lambda: start+1000)
    assert watch.run(state, "tick")["captured"] == 1
    monkeypatch.setattr(ledger, "now", lambda: start+STEP-20000)
    def probe(t):
        assert t == start+STEP
        return Sample(t).finish(t+STEP+3000)
    monkeypatch.setattr(watch, "capture", probe)
    for _ in range(2):
        assert watch.run(state, "tick")["depth_samples"] == 1
    end = start+ledger.DAY
    data = {c: dict(bars=[dict(s=c, i="5m", t=t, T=t+STEP-1, o=1000, h=1005, l=995, c=1000)
                          for t in range(start, end, STEP)],
                    rates={str(t): 0. for t in range(start, end, HOUR)}) for c in COINS}
    monkeypatch.setattr(ledger, "market", lambda _: data)
    monkeypatch.setattr(ledger, "now", lambda: end+3*STEP)
    watch.run(state, "tick")
    report = watch.run(state, "report")
    assert report["coverage"] == [0, 72]
    assert set(report["books"]) == {k for k, v in ARMS.items() if v.wait}
    assert report["books"]["specialist_5"]["maker_fills"] == 3
    assert report["books"]["specialist_5"]["covered_maker_entries"] == 0
