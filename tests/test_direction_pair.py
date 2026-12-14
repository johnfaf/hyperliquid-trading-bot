from math import isclose

import pytest

from scripts.run_direction_pair import verify_arms
from src.backtest.direction_pair import attribute, direction, overlay, passive_run, post_eth, select
from src.backtest.lower_turnover import (
    CAPITAL, DAY, STEP, Candle, Position, compare, utc,
)


T = 100 * DAY


def candle(price, width=0.):
    return Candle(price, price + width, price - width, price)


def weekly(side=1):
    return Position(T, T + STEP, T + 7 * DAY - STEP, {"BTC": side}, {})


def pair(side=1, z=2.5):
    return Position(T, T + STEP, T + 5 * STEP, {"ETH": .4 * side, "BTC": -.6 * side}, {"z": -side * z})


def tapes():
    return {s: {T + i * STEP: candle(v, 1.) for i in range(6)}
            for s, v in (("BTC", 50000.), ("ETH", 2000.))}


def test_direction_excludes_the_entry_day_and_requires_alignment():
    for side in (1, -1):
        tape = {T - i * DAY - STEP: candle(50000. - side * i * 100) for i in range(31)}
        assert direction(tape, T)["direction"] == side
        tape[T] = candle(1.)
        tape[T + STEP] = candle(100000.)
        kept, skipped, receipt = select([weekly(side)], tape, "direction")
        assert len(kept) == 1 and not skipped and receipt[0]["direction"] == side
        assert not select([weekly(-side)], tape, "direction")[0]
    flat = {T - i * DAY - STEP: candle(100.) for i in range(31)}
    assert direction(flat, T)["direction"] == 0 and not select([weekly()], flat, "direction")[0]


def test_threshold_does_not_free_later_slots():
    chosen, skipped, _ = select([pair(z=2.49)], {}, "wider")
    assert not chosen and skipped == {utc(T): "filter"}
    assert select([pair(-1)], {}, "wider")[0] == [pair(-1)]


@pytest.mark.parametrize("side", (1, -1))
def test_resting_limit_only_crosses_strictly_during_first_bar(side):
    tape = tapes()["ETH"]
    p = pair(side)
    state, limit = post_eth(tape, p)
    assert state == "crossed" and limit == 2000. - side * .05
    tape[p.entry] = candle(2000., .05)
    tape[p.entry + STEP] = candle(2000., 125.)
    assert post_eth(tape, p) == ("expired", limit)
    tape[p.entry] = candle(limit - side, 25.)
    assert post_eth(tape, p) == ("rejected", limit)


@pytest.mark.parametrize("side", (1, -1))
def test_passive_fee_hedge_latency_and_budget(side):
    books, p = tapes(), pair(side)
    rates = {"BTC": {}, "ETH": {}}
    books["BTC"][p.entry + STEP] = candle(51000.)
    limit = post_eth(books["ETH"], p)[1]
    normal = passive_run([(p, limit)], books, rates, "base")
    later = passive_run([(p, limit)], books, rates, "base", 2)
    row = normal["fills"][0]
    eth, btc = row["legs"]
    assert row["hedge"] == utc(p.entry + STEP)
    assert btc["entry"] == pytest.approx((51000. - side * .5) * (1 - side * .0001))
    assert eth["fees"] == pytest.approx(eth["quantity"] * (limit * .00015 + eth["exit"] * .00045))
    used = eth["entry"] * eth["quantity"] * 1.00015 + btc["entry"] * btc["quantity"] * 1.00045
    assert CAPITAL - 4 < used <= CAPITAL
    assert row["gross"] - row["spread"] - row["slippage"] - row["fees"] - row["funding"] == pytest.approx(row["net"])
    assert normal["net"] != later["net"]
    # No pre-fill BTC extrema are available to hedge or inflate marked risk.
    books["BTC"][p.entry] = candle(50000., 40000.)
    assert passive_run([(p, limit)], books, rates, "base") == normal
    books["ETH"][p.entry] = candle(2000., 1000.)
    assert passive_run([(p, limit)], books, rates, "base")["drawdown_bound_pct"] > 15


def test_price_and_selection_effects_reconcile_on_original_quantities():
    p = pair()
    books, rates = tapes(), {"BTC": {}, "ETH": {}}
    original = compare([p], books, rates, 20.)
    result = overlay([p], original, books, rates, 20., passive=True)
    change = result["base"]["change"]
    assert not change["skipped"] and change["fixed_size_fee_saving"] > 0
    assert isclose(change["lift"], change["fixed_size_fee_saving"] + change["fixed_size_price_effect"]
                   + change["sizing"], abs_tol=1e-9)
    books["ETH"][p.entry] = candle(2000.)
    missed = overlay([p], original, books, rates, 20., passive=True)
    assert missed["base"]["trades"] == 0 and missed["base"]["measured_balance"] == CAPITAL
    effect = missed["base"]["change"]
    assert effect["selection"]["expired"] == -original["base"]["net"]
    assert effect["fixed_size_fee_saving"] == 0 and effect["sizing"] == 0
    with pytest.raises(ValueError, match="unmatched"):
        attribute(original["base"], missed["base"], {}, True)


def test_missing_funding_bad_hedge_and_control_drift_fail_closed():
    p = pair()
    books, rates = tapes(), {"BTC": {}, "ETH": {}}
    limit = post_eth(books["ETH"], p)[1]
    with pytest.raises(ValueError, match="window"):
        passive_run([(p, limit)], books, rates, "base", 0)
    exit_at = T + DAY
    books["ETH"][exit_at] = candle(2100.)
    with pytest.raises(KeyError):
        passive_run([(p._replace(exit=exit_at), limit)], books, rates, "base")
    prior = {"results": {"momentum": {"stress": 2}, "pair": {"stress": 1}}}
    with pytest.raises(ValueError, match="pair diverged"):
        verify_arms({"momentum": {"stress": 2}, "pair": {"stress": 0}}, prior)
