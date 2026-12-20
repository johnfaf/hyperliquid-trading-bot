import json
from math import sqrt

import pytest

from scripts.check_btc_risk_budget import join
from scripts.entry_validation_data import month
from scripts.run_btc_risk_exits import verify_control
from src.backtest.btc_risk_exits import ARMS, WEEKLY_TARGET, plan, replay
from src.backtest.entry_validation import SETTLEMENT
from src.backtest.lower_turnover import CAPITAL, DAY, STEP, Candle, Position, compare, utc

T = 100 * DAY
P = 50000.


def flat(px):
    return Candle(px, px, px, px)


def signal(side=1, end=T + 9 * STEP):
    return Position(T, T + STEP, end, {"BTC": side}, {"vol_7d": .02, "vol_30d": .01})


@pytest.mark.parametrize("side", (1, -1))
def test_prior_peak_only_then_delayed_market_fill_through_gap(side):
    p = signal(side)
    tape = {i: flat(P) for i in range(T, p.exit + STEP, STEP)}
    tape[p.entry] = Candle(P, P + 2000, P - 2000, P)
    # The first bar both rallies and retraces: the order of those events is unknown.
    tape[p.entry + STEP] = flat(P + side * 900)
    exit_at = p.entry + 3 * STEP
    decision = plan(p, {t: bar for t, bar in tape.items() if t < exit_at - STEP}, "trail")
    assert decision.position.exit == exit_at
    assert decision.trigger == {"at": utc(exit_at - STEP), "line": P + side * 1000, "close": P + side * 900}
    tape[exit_at] = flat(P - side * 2000)
    assert plan(p, tape, "trail") == decision
    result = replay([p], tape, {}, 20., "trail")["base"]
    assert result["net"] < 0 and result["fills"][0]["reason"] == "trail"
    assert result["fills"][0]["legs"][0]["exit"] == pytest.approx((P - side * 2000.5) * (1 - side * .0001))


@pytest.mark.parametrize("side", (1, -1))
def test_daily_failure_funding_and_no_reentry(side):
    day = T + DAY
    p = signal(side, day + SETTLEMENT + STEP)
    tape = {u: flat(P) for u in range(T, day + 2 * STEP, STEP)}
    tape.update({T - i * DAY - STEP: flat(P - side * 10 * i) for i in range(31)})
    tape[day - STEP] = flat(P - side * 500)
    rates = {T + i * SETTLEMENT: .0001 for i in range(1, 4)}
    result = replay([p], tape, rates, 20., "combined")["base"]
    row, = result["fills"]
    assert row["exit"] == utc(day + STEP) and row["reason"] == "trend"
    assert row["trigger"]["at"] == utc(day)
    assert row["funding"] == pytest.approx(3 * P * side * row["legs"][0]["quantity"] * .0001)
    with pytest.raises(ValueError, match="overlapping"):
        replay([p, p._replace(decision=day + 2 * STEP)], tape, rates, 0., "combined")
    with pytest.raises(KeyError):
        replay([p], tape, {}, 20., "combined")


def test_risk_fraction_is_entry_only_and_keeps_cash_in_equity():
    p = signal()
    tape = {u: flat(P) for u in range(T, p.exit + STEP, STEP)}
    fraction = WEEKLY_TARGET / (sqrt(7) * .02)
    assert plan(p, {}, "dynamic").fraction == fraction
    assert plan(p._replace(features={"vol_7d": .001, "vol_30d": .02}), {}, "dynamic").fraction == fraction
    assert plan(p._replace(features={"vol_7d": .001, "vol_30d": .001}), {}, "dynamic").fraction == 1
    tape[p.entry] = Candle(P, P, P * .6, P)
    full = replay([p], tape, {}, 20., "direction")["base"]
    small = replay([p], tape, {}, 20., "dynamic")["base"]
    leg = small["fills"][0]["legs"][0]
    assert leg["entry"] * leg["quantity"] * 1.00045 <= CAPITAL * fraction
    assert small["after_overhead"] == pytest.approx(CAPITAL + leg["net"] - 20)
    assert small["drawdown_bound_pct"] == pytest.approx(full["drawdown_bound_pct"] * fraction, abs=.01)
    for invalid in (float("nan"), -1., float("inf")):
        with pytest.raises(ValueError):
            plan(p._replace(features={"vol_7d": .01, "vol_30d": invalid}), {}, "dynamic")


def test_exact_control_drift_and_recompounded_concentration():
    positions, tape = [], {}
    for i in range(6):
        start = T + 10 * STEP * i
        p = signal()._replace(decision=start, entry=start + STEP, exit=start + 5 * STEP)
        positions.append(p)
        tape.update({u: flat(P) for u in range(start, p.exit, STEP)})
        tape[p.exit] = flat(P + 1000 * (i + 1))
    previous = json.loads(json.dumps(compare(positions, {"BTC": tape}, {}, 20.)))
    current = replay(positions, tape, {}, 20., "direction")
    verify_control(current, previous)
    previous["stress"]["fills"][0]["net"] += .01
    with pytest.raises(ValueError, match="drift"):
        verify_control(current, previous)
    for arm in ARMS:
        stats = replay(positions, tape, {}, 20., arm)["stress"]
        assert stats["trades"] == 6 and stats["net_without_best_five"] == stats["fills"][0]["net"]


def test_join_rejects_disagreement_in_the_warmup():
    t = month(2024 * 12)
    old = ({"BTC": {t - STEP: flat(1)}, "ETH": {t - STEP: flat(2)}},)
    new = ({"BTC": {t - STEP: flat(9), t: flat(3)}, "ETH": {t - STEP: flat(2), t: flat(4)}},)
    with pytest.raises(ValueError, match="overlap mismatch"):
        join(old, new)
    new[0]["BTC"][t - STEP] = flat(1)
    assert join(old, new)[0]["BTC"] == {t - STEP: flat(1), t: flat(3)}
