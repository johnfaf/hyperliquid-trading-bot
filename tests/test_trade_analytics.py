"""What closed trades say about their source: one rule, and it looks at money."""
import random

import pytest

from src.analysis.trade_analytics import (
    _is_trade_tainted,
    money_verdict,
    normalise_hyperliquid_fill_history,
    return_stats,
    trade_return,
)


def _verdict(returns, judge_after=30, losing_t=2.0):
    return money_verdict(**return_stats(returns), judge_after=judge_after, losing_t=losing_t)


def test_a_result_is_measured_against_the_amount_moved():
    trade = {"entry_price": 100.0, "size": 2.0, "leverage": 5.0, "pnl": -10.0}
    assert trade_return(trade) == pytest.approx(-0.01)                      # $1,000 moved, $10 lost
    assert trade_return({**trade, "leverage": None}) == pytest.approx(-0.05)
    assert trade_return({**trade, "pnl": None}) is None
    assert trade_return({"pnl": -10.0}) is None                              # the row does not say how much moved


def test_few_wins_are_no_reason_to_stop_a_source():
    """A third of the trades wins 5%, the others lose 2%: the old rules asked for 40% to 50% wins and stopped it."""
    assert _verdict([0.05, -0.02, -0.02] * 20) == "healthy"


def test_a_source_that_clearly_loses_money_is_stopped_however_often_it_wins():
    assert _verdict([0.004, 0.004, 0.004, -0.03] * 15) == "losing"


def test_nothing_is_judged_before_there_are_enough_trades():
    assert _verdict([-0.02] * 29) == "insufficient"
    assert _verdict([-0.02] * 30) == "losing"
    assert _verdict([]) == "insufficient"


def test_a_bad_run_that_chance_explains_stops_nothing():
    """A source without any edge: chance alone must not stop it more than now and then."""
    chance = random.Random(7)
    stopped = sum(_verdict([chance.choice((0.05, -0.0195, -0.0195, -0.0195)) + 0.0021 for _ in range(60)]) == "losing"
                  for _ in range(400))
    assert stopped / 400 < 0.06


@pytest.mark.parametrize("meta, tainted", [
    ({"close_reason": "take_profit"}, False),
    ({}, False),
    ({"tainted": True}, True),
    ({"close_reason": "live_reconciled_closed", "live_mirror_status": "success"}, True),
    ({"reconciliation_reason": "live_reconciled_closed"}, True),
    ('{"tainted": true}', True),
])
def test_trades_whose_result_is_not_real_do_not_count(meta, tainted, monkeypatch):
    """A trade closed by the reconciler carries the middle price of that moment, not the price it was closed at."""
    assert _is_trade_tainted({"metadata": meta}) is tainted
    monkeypatch.setenv("ANALYTICS_INCLUDE_TAINTED", "1")
    assert not _is_trade_tainted({"metadata": meta})


def test_normalise_hyperliquid_fill_history_maps_closed_side_and_fees():
    rows = normalise_hyperliquid_fill_history(
        [
            {
                "coin": "SOL",
                "dir": "Open Short",
                "side": "sell",
                "time": 1700000000000,
                "closedPnl": "0",
                "fee": "0.10",
            },
            {
                "coin": "SOL",
                "dir": "Close Short",
                "side": "buy",
                "time": 1700000001000,
                "closedPnl": "-2.00",
                "fee": "0.40",
                "hash": "h2",
                "oid": 456,
            },
            {
                "coin": "ETH",
                "dir": "Open Long",
                "side": "buy",
                "time": 1700000002000,
                "sz": "2.0",
                "closedPnl": "-0.10",
                "fee": "0.10",
            },
            {
                "coin": "ETH",
                "dir": "Close Long",
                "side": "sell",
                "time": 1700000003000,
                "sz": "2.0",
                "closedPnl": "1.50",
                "fee": "0.25",
                "hash": "h1",
                "oid": 123,
            },
        ],
        limit=10,
        subtract_fees=True,
    )

    assert [row["coin"] for row in rows] == ["ETH", "SOL"]
    assert rows[0]["side"] == "long"
    assert rows[0]["pnl"] == 1.15
    assert rows[0]["metadata"]["total_fees_paid"] == 0.35
    assert rows[0]["metadata"]["matched_entry_fee_paid"] == 0.1
    assert rows[1]["side"] == "short"
    assert rows[1]["pnl"] == -2.4
    assert rows[1]["metadata"]["gross_pnl_before_fees"] == -2.0
