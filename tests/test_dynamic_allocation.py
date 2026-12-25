"""Local-only causal, book, tape and registration checks."""
import json
from hashlib import sha256

import pytest

from scripts import run_dynamic_allocation as watch
from scripts import run_market_selector as ledger
from scripts.dynamic_flow import groups
from scripts.replay_dynamic_allocation import replay, rejections
from scripts.replay_shared_sma import END, HOUR, STEP
from src.backtest.dynamic_allocation import SLEEVE, allocation, decide, features, level_fill, liquid, pressure, train
from src.backtest.lower_turnover import Candle
from src.backtest.maker_depth import Sample
from src.backtest.market_selector import COINS


def labels(days):
    return [dict(at=END-(days*24+i+2)*HOUR, end=END-(days*24+i+1)*HOUR, net_bps=12.,
                 coin="BTC", key="uptrend:breakout", market="trend") for i in range(30)]


def test_learning_windows_identical_floors_and_no_future_leak():
    data = labels(40)
    model = train(data, END)
    assert train(data + [dict(data[0], end=END, net_bps=-1e6)], END) == model
    row = features(list(range(100, 149)), END, None)
    picks = decide(row, model)
    assert picks["30"]["pooled"] is None
    assert all(picks[d]["pooled"] == "breakout" for d in ("60", "90", "365"))
    assert not decide(row, train(data[:-1], END))["365"]["pooled"]
    with pytest.raises(ValueError, match="future"):
        decide(dict(row, at=END-HOUR), model)


def test_consensus_is_one_allocation_not_two_orders():
    row = dict(vol=.5, reversal="range_long")
    assert allocation(row, dict(pooled="breakout", specialist="sma")) == ("breakout", 1., "agreement")
    assert allocation(row, dict(pooled="breakout", specialist=None))[1]*SLEEVE == pytest.approx(375)
    assert allocation(row, dict(pooled="breakdown", specialist="sma"), use_range=True)[0] is None
    assert allocation(row, dict(pooled=None, specialist=None), use_range=True)[0] == "range_long"
    assert not liquid(pressure(10, 100000), 1, 750)
    assert liquid(pressure(10, 100000), -1, 750)


def test_flow_ends_before_hour_and_cannot_infer_sells_from_missing_samples():
    minute = 60000
    data = [[t, 1, 1, 1, 1, 1, t+minute-1, 100, 1, 1, 60]
            for t in range(HOUR-STEP, HOUR+minute, minute)]
    assert list(groups(data, minute)) == [(HOUR, pressure(300, 200))]
    with pytest.raises(ValueError):
        list(groups(data[1:], minute))
    with pytest.raises(ValueError):
        pressure(float("nan"), 10)
    levels = [100.] + [100 + .1 * (i % 2) for i in range(47)] + [99.4]
    row = features(levels, END, None)
    assert row["raw"] == "range_long" and row["reversal"] is None
    assert features(levels, END, pressure(100, 50))["reversal"] == "range_long"
    assert features(levels, END, pressure(50, 100))["reversal"] is None


def test_real_book_never_substitutes_a_missing_price_or_unfilled_queue():
    q = dict(status="observed", bid=dict(limit=100, ahead_usd=100., depth_usd=4000.,
                                         at_usd=1000., through_usd=0.), ask=dict(limit=100.01))
    assert level_fill(None, 1, 1000, 100)[1] == "no_depth"
    assert level_fill(q, 1, 1000, 100)[1] == "expired"
    q["bid"]["at_usd"] += 100
    assert level_fill(q, 1, 1000, 100) == (100, "filled")
    assert level_fill(q, 1, 1500, 100)[1] == "thin"
    q["ask"]["limit"] = 101.
    assert level_fill(q, 1, 1000, 100)[1] == "wide_or_stale"


def test_shared_portfolio_and_individual_vetoes_are_separate():
    bar = Candle(10000, 10050, 9950, 10000)
    prices = {c: {t: bar for t in range(0, HOUR, STEP)} for c in COINS}
    row = dict(regime="uptrend", vol=1., cross=True, momentum="breakout", flow=pressure(1e6, 1e6))
    pick = dict(pooled="breakout", specialist="breakout")
    decisions = {(0, c): (row, {"365": pick, "90": pick}) for c in COINS}
    summary, trace = replay(prices, {}, decisions, 0, HOUR, "dynamic_365")
    assert len(trace) == 3 and 9900 < summary["high_used"] <= 10000
    assert all(v["decision_at"] == 0 and v["at"] == STEP for v in trace)
    blocked, _ = replay(prices, {}, decisions, 0, HOUR, "depth", quotes={})
    assert blocked["trades"] == 0 and blocked["attempts"]["no_depth"] == 3
    assert not replay(prices, {}, decisions, 0, HOUR, "veto")[1]
    rejected = list(rejections(prices, {}, decisions, 0, HOUR, hourly=False))
    assert len(rejected) == 3 and all(v["reason"] == "alternative_selected" for v in rejected)


def test_extended_capture_deduplicates_flow_and_excludes_late_prints():
    s = Sample(0, extended=True)
    s.quotes["BTC"] = (-100, -90, 99, 100, 10, 10, 10000, 20000)
    s.latest["BTC"] = STEP
    trade = dict(coin="BTC", time=1, tid=2, px=100, sz=1, side="B")
    s.ingest(dict(channel="trades", data=[trade, trade, dict(trade, time=STEP, tid=3)]), 3)
    v = s.finish(STEP+3000)["quotes"]["BTC"]
    assert v["buy"] == 100 and not v["sell"] and v["ask"]["depth_usd"] == 20000


def test_isolated_observer_sample_lifecycle(tmp_path, monkeypatch):
    source = tmp_path / "seed.json"
    source.write_text(json.dumps(dict(records=labels(2), cutoff=END)))
    monkeypatch.setattr(watch, "SEED", sha256(source.read_bytes()).hexdigest())
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    (tmp_path / ".archive-sha256").write_text("a"*64)
    state = tmp_path / "study"
    start = END+HOUR
    clock = [start-2*STEP]
    monkeypatch.setattr(ledger, "now", lambda: clock[0])
    assert not watch.run(state, "register", source)["orders_enabled"]
    monkeypatch.setattr(ledger, "capture", lambda *a: list(range(100, 149)))

    def capture(at, extended):
        assert extended and at in (start-STEP, start+STEP)
        clock[0] = at + STEP + 3000
        return Sample(at, extended=True).finish(clock[0])

    monkeypatch.setattr(watch, "capture", capture)
    clock[0] = start-STEP-30000
    assert watch.run(state, "tick")["flow_samples"] == 1
    clock[0] = start+60000
    assert watch.run(state, "tick")["captured"] == 1
    clock[0] = start+STEP-30000
    assert watch.run(state, "tick")["depth_samples"] == 1
    end = start + ledger.DAY
    market = {c: dict(bars=[dict(s=c, i="5m", t=t, T=t+STEP-1, o=1000, h=1005, l=995, c=1000)
                             for t in range(start, end, STEP)],
                      rates={str(t): 0. for t in range(start, end, HOUR)}) for c in COINS}
    monkeypatch.setattr(ledger, "market", lambda _: market)
    clock[0] = end+3*STEP
    watch.run(state, "tick")
    report = watch.run(state, "report")
    assert report["coverage"] == dict(flow=0, depth=0, expected=72)
    assert report["books"]["dynamic_365"]["trades"] == 3
    assert report["books"]["depth"]["trades"] == 0
