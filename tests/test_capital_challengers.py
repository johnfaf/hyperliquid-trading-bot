import math

import pytest

from scripts.capital_challenger_sources import proxy_funding_values
from src.backtest.capital_crypto import (
    BTC_HOLD, DAY, HOUR, MIN, BookFrame, Series, backdrop, btc_comparisons, dislocation, trade, trailed_exit,
)
from src.backtest.capital_shadow_book import Outcome, ShadowBook
from src.backtest.capital_stock import Quote, Session, TICKERS, relative_strength


def frame(t, mid=100., depth=500.):
    return BookFrame(t, mid - .005, mid + .005, depth, depth, depth * 2)


def test_shadow_book_compares_equal_opportunities_and_does_not_free_a_slot_after_miss():
    book = ShadowBook("active", "control")
    book.add(10, 30, "miss", lambda: {"active": Outcome("no_fill", "thin"), "control": Outcome("skip", "cash")})
    book.add(20, 40, "reserved", lambda: pytest.fail("occupied slots must not be evaluated"))
    book.add(31, 50, "missing", lambda: {"active": Outcome("unmeasured", "quotes"), "control": Outcome("skip", "cash")})
    book.add(55, 60, "closed", lambda: {"active": Outcome("filled", "proxy", 4., 3., 56, 59),
                                         "control": Outcome("filled", "proxy", 2., 1., 56, 59)})
    stats = book.report()
    assert (stats["opportunities"], stats["reserved_opportunities"], stats["paired"], stats["unpaired"]) == (4, 3, 2, 1)
    assert stats["arms"]["active"]["stress_per_paired_opportunity"] == 1.5
    assert stats["arms"]["active"]["stress_lift_vs"]["control"] == 2.
    assert stats["arms"]["control"]["states"]["occupied"] == 1


def test_no_fills_and_unmeasured_states_cannot_masquerade_as_earnings():
    with pytest.raises(ValueError):
        Outcome("unmeasured", "quotes", 0., 0.)
    with pytest.raises(ValueError):
        Outcome("filled", "bad", math.nan, 0., 1, 2)
    with pytest.raises(ValueError):
        Outcome("filled", "before entry", 0., 0., 2, 1)
    assert Outcome("unmeasured", "quotes").value() is None
    assert Outcome("skip", "cash").value() == 0


def test_uses_next_quote_and_does_not_invent_funding_or_top_depth():
    a, b = frame(HOUR - 1_000), frame(HOUR + 1_000, 99)
    series = Series({a.at: a, b.at: b})
    assert series.after(a.at, 3_000) is b
    assert series.before(a.at - 1, 30_000) is None
    assert trade(a, b, -1, {}).reason == "settled_funding_unavailable"
    assert trade(frame(a.at, depth=10), b, -1, {}).state == "no_fill"
    y = trade(a, b, -1, {HOUR: 1.})
    assert y.state == "filled" and y.stress < y.net and y.net > trade(a, b, -1, {HOUR: 0.}).net


def test_trail_prices_trigger_at_subsequent_quote_and_refuses_a_gap():
    entry = frame(0)
    levels = [entry, frame(5_000, 99.), frame(10_000, 98.5), frame(15_000, 99.5), frame(20_000, 101)]
    assert trailed_exit(Series({x.at: x for x in levels}), entry, MIN).at == 20_000
    assert trailed_exit(Series({0: entry, 20_000: frame(20_000)}), entry, MIN) is None


def test_btc_uses_only_prior_same_shape_controls_and_does_not_reuse():
    first, later = DAY * 2, DAY * 3
    frames = {}
    for t in (first, later, later + DAY):
        for n in range(5):
            at = t - n * HOUR
            frames[at] = frame(at)
        for at, px in ((t + 5_000, 100), (t + BTC_HOLD + 5_000, 98)):
            frames[at] = frame(at, px)
    series = Series(frames)
    assert backdrop(series, first) == backdrop(series, later)
    funding = {h: 0. for h in range(first, later + DAY + BTC_HOLD + HOUR, HOUR)}
    enter, _ = btc_comparisons(series, funding, [(later, "approved", later + 1_000)], first - MIN, later + DAY)
    row = enter["trace"][0]
    assert row.arms["matched_short"].entry_ms == first + 5_000
    unpaired, _ = btc_comparisons(series, funding, [(first, "approved", first + 1_000)], first - MIN, later + DAY)
    assert unpaired["trace"][0].arms["matched_short"].state == "unmatched"
    excluded, _ = btc_comparisons(series, funding, [(later, "approved", later)], first - MIN, later + DAY, [first])
    assert excluded["trace"][0].arms["matched_short"].state == "unmatched"


def test_basis_needs_as_of_interest_and_a_complete_cost_receipt():
    at = 4 * HOUR + MIN
    samples = [frame(at - 15 * MIN), frame(at - 5 * MIN), frame(at, 100.5), frame(at + 5_000, 100.5),
               frame(at + HOUR + 5_000, 100.)]
    spot = {at: 100., at - 15 * MIN: 100.}
    args = (Series({x.at: x for x in samples}), spot, spot)
    missing = dislocation(*args, Series({at - HOUR: 100., at + 1: 99.}), {5 * HOUR: 0.}, at - MIN, at + 2 * HOUR)
    assert missing["trace"][0].arms["confirmed"].state == "unmeasured"
    present = dislocation(*args, Series({at - HOUR: 100., at: 99.}), {5 * HOUR: 0.}, at - MIN, at + 2 * HOUR)
    assert present["paired"] == 1
    assert present["arms"]["confirmed"]["paired_fills"] == 1


def test_stock_signal_uses_day_close_and_prices_both_arms_in_the_same_later_sessions():
    sessions = []
    for i in range(7):
        prices = dict.fromkeys(TICKERS, 100.)
        if i >= 1:
            prices.update(dict.fromkeys(TICKERS, 99.))
            prices.update(SPY=98., XLK=100.)
        sessions.append(Session(f"2026-01-{i + 1:02d}", i * DAY, i * DAY + 6 * HOUR, prices, frozenset()))
    seen = []

    def quote(s, at):
        seen.append((s, at))
        return Quote(at + 1_000, 100, 100.01, 100, 100)

    result = relative_strength(sessions, quote, "2026-01-02", "2026-01-08")
    assert result["paired"] == 1
    assert result["trace"][0].key == "XLK"
    assert seen == [("XLK", 2 * DAY + 5 * MIN), ("XLK", 5 * DAY + 5 * MIN),
                    ("SPY", 2 * DAY + 5 * MIN), ("SPY", 5 * DAY + 5 * MIN)]
    assert result["arms"]["relative_strength"]["stress_lift_vs"]["spy_on_same_dates"] == 0


def test_proxy_funding_keeps_exact_receipts_and_requires_two_earlier_spot_prices():
    hour = HOUR * 2

    class Stub:
        def funding(self, _start, _end):
            return [{"coin": "BTC", "time": hour + d, "fundingRate": ".001"} for d in (0, HOUR, 2 * HOUR)]

    a = {hour - 4 * MIN: 200., hour + HOUR - 4 * MIN: 100., hour + 2 * HOUR: 100.}
    b = {hour - 4 * MIN: 200., hour + HOUR - 4 * MIN: 100.1, hour + 2 * HOUR - 4 * MIN: 100.}
    values = proxy_funding_values(Stub(), hour, hour + 3 * HOUR, {hour: .09}, a, b)
    assert values == {hour: .09, hour + HOUR: pytest.approx(.10005)}
