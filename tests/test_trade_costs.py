"""What a trade costs: fees, the coin's real spread, and funding when it has to be paid."""
from types import SimpleNamespace

import pytest

import config
from src.signals.trade_costs import estimate_signal_costs_bps, half_spread

FEEDS = "src.data.hyperliquid_client.get_asset_contexts"


def _signal(coin="BTC", side="long", **more):
    return SimpleNamespace(coin=coin, side=SimpleNamespace(value=side), **more)


@pytest.fixture(autouse=True)
def market(monkeypatch):
    monkeypatch.setattr(config, "PAPER_TRADING_MAKER_FEE_BPS", 0.2)
    monkeypatch.setattr(config, "PAPER_TRADING_TAKER_FEE_BPS", 2.5)
    monkeypatch.setattr(config, "PAPER_TRADING_DEFAULT_EXECUTION_ROLE", "taker")
    monkeypatch.setattr(config, "TRADE_QUALITY_EXPECTED_SLIPPAGE_BPS", 5.0)
    monkeypatch.setattr(config, "TRADE_COSTS_DEFAULT_HOLDING_HOURS", 24.0)
    seen = {"BTC": {"funding": 0.0001, "impactPxs": ["99.99", "100.01"]},
            "THIN": {"funding": 0.0, "impactPxs": ["99", "101"]}}
    monkeypatch.setattr(FEEDS, lambda: seen)
    return seen


def test_fees_spread_and_a_day_of_funding():
    costs = estimate_signal_costs_bps(_signal())
    assert costs["fees_bps"] == pytest.approx(5.0)
    assert costs["slippage_bps"] == pytest.approx(10.0)          # half the spread is only 1, so the usual 5 count
    assert costs["funding_bps"] == pytest.approx(24.0)           # 24 hours at 0.01%, paid by a long
    assert costs["total_bps"] == pytest.approx(39.0)


def test_resting_orders_cost_less(monkeypatch):
    monkeypatch.setattr(config, "PAPER_TRADING_DEFAULT_EXECUTION_ROLE", "maker")
    assert estimate_signal_costs_bps(_signal())["fees_bps"] == pytest.approx(2.7)


def test_a_wide_spread_is_paid_twice():
    assert half_spread("THIN") == pytest.approx(0.01)
    assert estimate_signal_costs_bps(_signal("THIN"))["slippage_bps"] == pytest.approx(200.0)


def test_funding_that_would_be_received_makes_nothing_cheaper():
    costs = estimate_signal_costs_bps(_signal(side="short"))
    assert costs["funding_bps"] == pytest.approx(-24.0) and costs["total_bps"] == pytest.approx(15.0)


def test_funding_counts_for_as_long_as_the_trade_may_stay_open():
    costs = estimate_signal_costs_bps(_signal(risk=SimpleNamespace(time_limit_hours=8.0)))
    assert costs["holding_hours"] == 8.0 and costs["funding_bps"] == pytest.approx(8.0)
    assert estimate_signal_costs_bps(_signal(), holding_hours=48)["funding_bps"] == pytest.approx(48.0)


@pytest.mark.parametrize("prices", [None, [], ["0", "1"], ["101", "99"], ["x", "y"], [None, None], ["1", "inf"]])
def test_an_unusable_answer_counts_as_no_spread(market, prices):
    market["BTC"]["impactPxs"] = prices
    assert half_spread("BTC") == 0.0


def test_no_answer_leaves_the_fees_and_the_usual_slippage(monkeypatch):
    def broken():
        raise ConnectionError("down")

    monkeypatch.setattr(FEEDS, broken)
    assert half_spread("BTC") == 0.0
    assert estimate_signal_costs_bps(_signal())["total_bps"] == pytest.approx(15.0)
    monkeypatch.setattr(FEEDS, dict)
    assert estimate_signal_costs_bps(_signal())["total_bps"] == pytest.approx(15.0)
