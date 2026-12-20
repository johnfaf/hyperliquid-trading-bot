from types import SimpleNamespace

import pytest

from scripts import run_recovery_shadow as shadow
from scripts.run_portfolio_regime import snapshot
from src.backtest.btc_risk_exits import Plan
from src.backtest.exit_protection import DAY, STEP, WEEK, settlements, utc
from src.backtest.lower_turnover import Candle, Position
from src.backtest.portfolio_breadth import BASKET
from src.backtest.portfolio_regime import ARMS, PRIMARY, TRAIN, allocate, choose, classify, cluster, profit_lock
from src.backtest.portfolio_selection import Order
from src.backtest.shared_portfolio import SYMBOLS

W = 1796601600000


def state(**extra):
    return {"sides": dict.fromkeys(SYMBOLS, 1), "eth_leads": True, "breadth": 1,
            "carry": {s: {"eligible": False} for s in SYMBOLS}, "sigma": dict.fromkeys(SYMBOLS, .03),
            "eth_factor": .25, "pairs": dict.fromkeys(("BTCETH", "BTCSOL", "ETHSOL"), 1.),
            "regime": "up", **extra}


def test_shock_overrides_consensus():
    quiet = [.01, -.01] * 15
    fast = [0.] * 29 + [.08]
    trend = dict.fromkeys(SYMBOLS, 1)
    assert classify(dict.fromkeys(SYMBOLS, quiet), trend) == "up"
    assert classify(dict.fromkeys(SYMBOLS, quiet), dict(BTC=-1, ETH=1, SOL=0)) == "range"
    assert classify(dict.fromkeys(SYMBOLS, fast), trend) == "unstable"
    # Constant large moves also exceed the absolute daily move limit when dispersion is tiny.
    assert classify(dict.fromkeys(SYMBOLS, [.01] * 30), trend) == "unstable"
    assert not allocate("regime", state(regime="down"))
    assert not allocate(PRIMARY, state(regime="unstable"))
    assert sum(x.weight for x in allocate("regime", state(regime="range"))) == pytest.approx(.5)


def test_no_redistribution_or_broken_hedges():
    eth = allocate("eth", state())
    assert [x.weight for x in eth] == pytest.approx([.2, .15, .2])
    s = state(sides={"ETH": 1}, regime="unstable")
    s["carry"]["BTC"]["eligible"] = True
    assert allocate(PRIMARY, s) == [Order("BTC", -1, .2, "basis", 7)]
    assert cluster([], s) == 1.
    with pytest.raises(ValueError):
        allocate("unknown", s)


def test_no_negative_correlation_credit():
    book = state(eth_leads=False)
    legs = allocate("combined_off", book)
    assert cluster(legs, book) == pytest.approx(1 / 3 ** .5)
    assert cluster([legs[0]], book) == 1.
    assert cluster([legs[0], legs[1]._replace(side=-1)], book) == 1.
    assert all(p.rule == "lock" for p in allocate(PRIMARY, book))


@pytest.mark.parametrize("side", [1, -1])
def test_lock_waits_for_close_and_an_extra_bar_without_displacing_earlier_exit(side):
    p = Position(W, W + STEP, W + 10 * STEP, {"ETH": side}, {"vol_7d": .01, "vol_30d": .02})
    prior = Plan(p, 1., "weekly", None)
    tape = {p.entry: Candle(100, 110, 90, 100 + side * 3),
            p.entry + STEP: Candle(100, 110, 90, 100 + side)}
    result = profit_lock(p, tape, prior)
    assert result.position.exit == W + 4 * STEP
    assert result.trigger["at"] == utc(W + 3 * STEP)
    assert result.trigger["line"] == 100 + 1.5 * side
    earlier = prior._replace(position=result.position)
    assert profit_lock(p, tape, earlier) == earlier


def test_snapshot_excludes_all_unclosed_bars_and_funding():
    def candle(v):
        return Candle(v, v, v, v)

    history = {W - STEP - i * DAY: candle(140 - i + .75 * (i % 2)) for i in range(31)}
    prices = {s: dict(history) for s in SYMBOLS}
    rates = {s: dict.fromkeys(settlements(s, W - WEEK - 1, W - 1), .0001) for s in SYMBOLS}
    spot = {s: {W - i * DAY: candle(140 - i) for i in range(1, 34)} for s in BASKET}
    spot.update({s: {W - STEP: candle(140)} for s in SYMBOLS})
    initial = snapshot(W, prices, rates, spot)
    assert initial["regime"] == "up"
    for tape in (*prices.values(), *rates.values(), *spot.values()):
        tape.update({W: None, W + STEP: None, W + 3 * DAY: None})
    assert initial == snapshot(W, prices, rates, spot)
    prices["ETH"][W - STEP] = candle(136)
    assert snapshot(W, prices, rates, spot)["eth_factor"] == .25


def test_walk_requires_complete_contiguous_labels():
    outcomes = {k: (1., 1., 1., 0.) for k in ARMS}
    outcomes["eth"] = (1.002, 1.002, 1., 0.)
    outcomes["lock"] = (1.003, 1.003, .75, .25)
    history = [(W - i * WEEK, outcomes) for i in range(TRAIN, 0, -1)]
    assert choose(history, W)["selected"] == "eth"
    for bad in (history[:-1], history + [(W, outcomes)], history[:-1] + [history[-2]]):
        with pytest.raises(ValueError, match="completed"):
            choose(bad, W)


def test_regime_registration_separate_and_replay_checks_original_plan(monkeypatch):
    prior = shadow.protocol("f" * 40, W - DAY)
    reg = shadow.protocol("f" * 40, W - DAY, regime=True)
    assert reg["id"] != prior["id"] and reg["arms"] == list(ARMS)
    assert not reg["orders_enabled"] and not reg["live_approved"]
    monkeypatch.setattr(shadow.feed, "warm", lambda *_: ())
    monkeypatch.setattr(shadow.portfolio_regime, "observe", lambda *a, **kw: state(regime="unstable"))
    monkeypatch.setattr(shadow.feed, "complete", lambda *_: SimpleNamespace(prices={}, rates={}, spot={}))
    cursor = shadow.initial(reg)
    shadow.transition(cursor, reg, {"warm": {"w": W}, "elapsed": None})
    assert cursor["accounts"][PRIMARY]["cash"] == 9980
    assert cursor["plans"][PRIMARY] == shadow.digest([])
    cursor["plans"]["combined_off"] = "changed"
    with pytest.raises(ValueError, match="changed"):
        shadow.transition(cursor, reg, {"warm": {"w": W + WEEK}, "elapsed": {"w": W}})
