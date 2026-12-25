"""The shared simulator: fills, exits, costs, funding, limits, and no peeking ahead."""
import numpy as np
import pytest

from src.backtest.simulator import HOUR_MS, Costs, Exits, Limits, Market, Order, simulate, summarize

BAR = 300_000
FREE = Costs(fee_bps=0, slippage_bps=0, assumed_funding_bps_8h=0)
WIDE = Limits(max_positions=10, max_exposure=100)


def market(rows, step=BAR, start=0, funding=None):
    """rows of (open, high, low, close)."""
    return Market(start + np.arange(len(rows)) * step, *np.array(rows, dtype=float).T, funding=funding)


def flat(count, price=100.0):
    return [(price,) * 4] * count


def order(time=0, side=1, coin="X", fraction=1.0, leverage=1.0, priority=0.0, **exits):
    return Order(coin, side, time, fraction, Exits(**{"stop_pct": 0.05, **exits}), leverage, priority)


def only_trade(rows, order_, **kwargs):
    result = simulate({"X": market(rows)}, [order_], capital=1_000, **{"costs": FREE, "limits": WIDE, **kwargs})
    (trade,) = result.trades
    return trade


# --- fills --------------------------------------------------------------------------------

def test_order_fills_at_the_first_open_after_the_signal_is_known():
    rows = [(100, 100, 100, 100), (101, 103, 101, 102), (104, 104, 104, 104)]

    assert only_trade(rows, order(time=BAR))["entry_price"] == 101       # Known exactly at the open
    assert only_trade(rows, order(time=BAR + 1))["entry_price"] == 104   # Known just after it


def test_signal_without_a_timely_bar_is_dropped():
    bars = Market([0, 5 * HOUR_MS, 6 * HOUR_MS], *np.full((4, 3), 100.0))

    result = simulate({"X": bars}, [order(time=HOUR_MS)], costs=FREE, limits=Limits(max_delay_ms=HOUR_MS))

    assert result.trades == [] and result.rejected == {"no_price": 1}


@pytest.mark.parametrize("side,gross", [(1, 100.0), (-1, -100.0)])
def test_costs_are_charged_on_both_sides(side, gross):
    rows = [(100, 100, 100, 100), (110, 110, 110, 110)]
    trade = only_trade(rows, order(side=side, stop_pct=0.5), costs=Costs(10, 20, 0))

    entry, exit_ = 100 * (1 + side * 0.002), 110 * (1 - side * 0.002)
    quantity = 1_000 / entry
    assert (trade["entry_price"], trade["exit_price"]) == (pytest.approx(entry), pytest.approx(exit_))
    assert trade["gross"] == pytest.approx(gross, rel=0.01)
    assert trade["fees"] == pytest.approx((1_000 + quantity * exit_) * 0.001)
    assert trade["net"] == pytest.approx(side * quantity * (exit_ - entry) - trade["fees"])
    assert trade["net"] == pytest.approx(trade["gross"] - trade["fees"] - trade["slippage"])


# --- exits --------------------------------------------------------------------------------

def mirrored(rows, side):
    """Turn a long scenario into the matching short one around 100."""
    return rows if side > 0 else [(200 - o, 200 - low, 200 - high, 200 - c) for o, high, low, c in rows]


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("rows,exits,reason,price", [
    ([(100, 101, 94, 96)], {}, "stop_loss", 95),
    ([(100, 100, 100, 100), (90, 91, 89, 90)], {}, "stop_loss", 90),                       # Gapped past the stop
    ([(100, 111, 99, 105)], {"target_pct": 0.1}, "take_profit", 110),
    ([(100, 111, 94, 105)], {"target_pct": 0.1}, "stop_loss", 95),                          # Both touched: assume worst
    ([(100, 100, 100, 100)] * 3, {"max_hold_ms": 2 * BAR}, "time_limit", 100),
    ([(100, 104, 100, 104), (104, 104, 101, 102)], {"trail_pct": 0.02, "trail_after_pct": 0.03}, "trailing_stop", None),
    ([(100, 104, 100, 101), (101, 101, 99.5, 100)], {"trail_pct": 0.02, "trail_after_pct": 0.03}, "end_of_data", 100),
    ([(100, 104, 100, 104), (104, 104, 99, 99)],
     {"breakeven_after_pct": 0.03, "breakeven_buffer_pct": 0.01}, "trailing_stop", 101),
])
def test_exit_rules_for_longs_and_shorts(side, rows, exits, reason, price):
    trade = only_trade(mirrored(rows, side), order(side=side, **exits))

    assert trade["reason"] == reason
    if price is not None:
        assert trade["exit_price"] == pytest.approx(price if side > 0 else 200 - price)
    assert trade["ambiguous"] is (rows[0][1] == 111 and rows[0][2] == 94)


def test_trail_uses_closes_so_the_high_of_the_same_bar_cannot_trigger_it():
    # The bar spikes to 120 and closes at 118. Trailing from the spike would claim an exit at 117.6.
    rows = [(100, 120, 100, 118), (118, 118, 115, 116)]
    trade = only_trade(rows, order(trail_pct=0.02))

    assert trade["exit_index"] == 1
    assert trade["exit_price"] == pytest.approx(118 * 0.98)


def test_trailing_stop_remembers_the_peak_of_a_long_trade():
    """The peak of 110 is hundreds of bars before the exit; the later 109s alone would not trigger it."""
    prices = [100 + i * 0.05 for i in range(201)] + [109] * 400 + [107.5]
    trade = only_trade([(p,) * 4 for p in prices], order(trail_pct=0.02))

    assert (trade["exit_index"], trade["reason"], trade["exit_price"]) == (601, "trailing_stop", 107.5)


def test_high_leverage_is_liquidated_before_a_wide_stop():
    trade = only_trade([(100, 100, 90, 95)], order(stop_pct=0.2, leverage=20))

    assert trade["reason"] == "liquidation" and trade["exit_price"] == pytest.approx(95.25)


def test_reverse_signal_closes_at_the_open_and_only_then_can_a_new_trade_start():
    rows = [(100, 100, 100, 100), (102, 103, 102, 103), (104, 104, 104, 104)]
    orders = [order(0), order(BAR, side=-1), order(2 * BAR, side=-1)]

    result = simulate({"X": market(rows)}, orders, costs=FREE, limits=WIDE)

    assert [(t["side"], t["entry_price"], t["exit_price"], t["reason"]) for t in result.trades] == [
        ("long", 100, 102, "signal_reverse"), ("short", 104, 104, "end_of_data")]


def test_reverse_signal_can_be_ignored():
    orders = [order(0, on_reverse_signal=False), order(BAR, side=-1)]

    result = simulate({"X": market(flat(3))}, orders, costs=FREE, limits=WIDE)

    assert len(result.trades) == 1 and result.rejected == {"already_open": 1}


@pytest.mark.parametrize("exit_bar,allowed", [(11, True), (12, False), (23, False)])
def test_cooldown_covers_exits_inside_the_signal_candle(exit_bar, allowed):
    """The second hourly candle is bars 12-23. An exit inside it blocks its own signal, known at bar 24."""
    rows = flat(48)
    rows[exit_bar] = (100, 100, 94, 100)
    orders = [order(0), order(2 * HOUR_MS)]

    result = simulate({"X": market(rows)}, orders, costs=FREE, limits=Limits(10, 100, cooldown_ms=HOUR_MS))

    assert (len(result.trades) == 2) is allowed


# --- funding ------------------------------------------------------------------------------

@pytest.mark.parametrize("side,paid", [(1, 1.0), (-1, -1.0)])
def test_positive_funding_is_paid_by_longs_and_received_by_shorts(side, paid):
    bars = market(flat(24), step=HOUR_MS, funding=([0, 8 * HOUR_MS, 16 * HOUR_MS], [0.01, 0.001, 0.002]))

    result = simulate({"X": bars}, [order(0, side=side, max_hold_ms=8 * HOUR_MS)], capital=1_000, costs=FREE, limits=WIDE)

    # Opened at a settlement: that one is not owed. Held through the next: that one is.
    assert result.trades[0]["funding"] == pytest.approx(paid)
    assert result.trades[0]["net"] == pytest.approx(-paid)
    assert result.funding_assumed is False


@pytest.mark.parametrize("side", [1, -1])
def test_unknown_funding_is_a_cost_to_both_sides_and_is_reported(side):
    result = simulate({"X": market(flat(17), step=HOUR_MS)}, [order(0, side=side, max_hold_ms=16 * HOUR_MS)],
                      capital=1_000, costs=Costs(0, 0, 1.0), limits=WIDE)

    assert result.trades[0]["funding"] == pytest.approx(0.2)
    assert result.funding_assumed is True


def test_funding_is_assumed_only_for_the_part_without_history():
    bars = market(flat(41), step=HOUR_MS, funding=([0, 8 * HOUR_MS, 16 * HOUR_MS], [0.0, 0.0, 0.0]))

    result = simulate({"X": bars}, [order(0, max_hold_ms=40 * HOUR_MS)], capital=1_000, costs=Costs(0, 0, 1.0), limits=WIDE)

    assert result.trades[0]["funding"] == pytest.approx(0.2)   # Known to hour 24, assumed for 16 hours


# --- one shared account -------------------------------------------------------------------

def test_position_and_exposure_limits_apply_across_coins():
    markets = {coin: market(flat(3)) for coin in "ABC"}
    orders = [order(0, coin=c, fraction=0.6, priority=p) for c, p in (("A", 0.1), ("B", 0.9), ("C", 0.5))]

    by_count = simulate(markets, orders, costs=FREE, limits=Limits(max_positions=1, max_exposure=10))
    by_size = simulate(markets, orders, costs=FREE, limits=Limits(max_positions=10, max_exposure=1.2))

    assert [t["coin"] for t in by_count.trades] == ["B"]   # Highest priority first
    assert [t["coin"] for t in by_size.trades] == ["B", "C"]
    assert by_size.rejected == {"max_exposure": 1}


def test_size_follows_the_account_and_a_wiped_out_account_stops():
    rows = [(100, 100, 100, 100), (100, 100, 49, 49), (50, 50, 50, 50), (50, 50, 50, 50), (50, 50, 50, 50)]
    half = simulate({"X": market(rows)}, [order(0, stop_pct=0.5), order(2 * BAR)], capital=1_000, costs=FREE, limits=WIDE)
    gone = simulate({"X": market(rows)}, [order(0, stop_pct=0.5, fraction=2), order(2 * BAR)], capital=1_000, costs=FREE, limits=WIDE)

    assert [round(t["notional"]) for t in half.trades] == [1_000, 500]
    assert len(gone.trades) == 1 and gone.rejected == {"no_equity": 1}


def random_setup(seed, bars=3_000):
    rng = np.random.default_rng(seed)
    markets, orders = {}, []
    for coin in "ABCD":
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.003, bars)))
        open_ = np.r_[100, close[:-1]] * (1 + rng.normal(0, 0.0005, bars))
        high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.002, bars))
        low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.002, bars))
        settlements = np.arange(0, bars * BAR, 8 * HOUR_MS)
        markets[coin] = Market(np.arange(bars) * BAR, open_, high, low, close,
                               funding=(settlements, rng.normal(0, 1e-4, len(settlements))))
        orders += [
            Order(coin, int(rng.choice([-1, 1])), int(t) * HOUR_MS, 0.4,
                  Exits(0.02, 0.04, trail_pct=0.01, trail_after_pct=0.01, max_hold_ms=12 * HOUR_MS))
            for t in np.sort(rng.choice(bars // 12, 120, replace=False))
        ]
    return markets, orders


@pytest.mark.parametrize("seed", range(3))
def test_account_adds_up(seed):
    markets, orders = random_setup(seed)

    result = simulate(markets, orders, capital=2_000)

    assert len(result.trades) > 50
    assert result.curve[-1] == pytest.approx(2_000 + sum(t["net"] for t in result.trades))
    for t in result.trades:
        assert t["entry_time"] <= t["exit_time"]
        assert t["net"] == pytest.approx(t["gross"] - t["fees"] - t["slippage"] - t["funding"])
    assert summarize(result)["max_drawdown_pct"] >= max(0, -(result.final / 2_000 - 1) * 100) - 0.01


@pytest.mark.parametrize("seed", range(3))
def test_the_past_does_not_change_when_the_future_does(seed):
    markets, orders = random_setup(seed)
    cut = 1_800 * BAR
    rng = np.random.default_rng(99)
    changed = {}
    for coin, m in markets.items():
        later = m.time >= cut
        scale = np.where(later, rng.uniform(0.5, 2.0), 1.0)
        changed[coin] = Market(m.time, m.open * scale, m.high * scale, m.low * scale, m.close * scale)
    known = {coin: Market(m.time, m.open, m.high, m.low, m.close) for coin, m in markets.items()}

    def finished(some_markets):
        return [t for t in simulate(some_markets, orders).trades if t["exit_time"] + BAR <= cut]

    before = finished(known)
    assert len(before) > 30
    assert finished(changed) == before


def test_equity_curve_marks_open_positions():
    rows = [(100, 100, 100, 100)] * 12 + [(100, 110, 100, 110)] + [(110, 110, 110, 110)] * 23

    result = simulate({"X": market(rows)}, [order(0, stop_pct=0.5)], capital=1_000, costs=FREE, limits=WIDE)

    assert result.curve.tolist() == [pytest.approx(1_000), pytest.approx(1_100), pytest.approx(1_100)]


def test_window_closes_open_positions_at_its_end_and_ignores_outside_orders():
    result = simulate({"X": market(flat(48))}, [order(0), order(HOUR_MS), order(3 * HOUR_MS)],
                      start=HOUR_MS, end=2 * HOUR_MS, limits=WIDE)

    (trade,) = result.trades
    assert (trade["entry_time"], trade["exit_index"], trade["reason"]) == (HOUR_MS, 23, "end_of_data")


@pytest.mark.parametrize("arrays", [
    ([0, 0], [1, 1], [1, 1], [1, 1], [1, 1]),                 # Repeated time
    ([0, 1], [1, 1], [1, 1], [1, 1], [1, float("nan")]),
    ([0, 1], [1, 1], [1, 1], [1, 1], [1, 0]),
    ([0, 1], [1, 1], [1, 0.9], [0.5, 0.5], [1, 1]),            # High below the close
    ([0], [1, 1], [1, 1], [1, 1], [1, 1]),
])
def test_bad_market_data_is_refused(arrays):
    with pytest.raises(ValueError):
        Market(*arrays)


@pytest.mark.parametrize("bad", [{"side": 0}, {"fraction": 0}, {"stop_pct": 0}])
def test_bad_orders_are_refused(bad):
    with pytest.raises(ValueError, match="invalid order"):
        simulate({"X": market(flat(3))}, [order(**bad)])


def test_summary_of_an_idle_strategy():
    out = summarize(simulate({"X": market(flat(24))}, []))
    assert (out["return_pct"], out["trades"], out["max_drawdown_pct"]) == (0, 0, 0)
