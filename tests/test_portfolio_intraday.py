from decimal import Decimal
from math import exp

import pytest

from scripts.check_mainnet_receipts import check
from scripts.portfolio_mainnet import END, HOUR, START, bars, depth, impact, load_market, sweep
from src.backtest.exit_protection import DAY, STEP, WEEK
from src.backtest.lower_turnover import Candle
from src.backtest.portfolio_intraday import BASKET, POLICIES, breadth_state, check_exit, play, prepare
from src.backtest.shared_portfolio import CAPITAL, SYMBOLS, utc


def flat(price):
    return Candle(price, price, price, price)


def basket():
    return {s: {START - DAY * i: flat(100 - i) for i in range(1, 34)} for s in BASKET}


def test_multiple_confirmations_are_causal():
    spot = basket()
    for s in BASKET[4:]:
        spot[s][START - DAY] = flat(30)
    state = breadth_state(spot, START)
    assert state == {"original": 1, "strong": 0, "daily": [1, 1, 1], "persistent": 1}
    for s in BASKET:
        spot[s][START] = flat(2)
        spot[s][START + DAY] = flat(10000)
    assert breadth_state(spot, START) == state
    for s in BASKET[:4]:
        spot[s][START - 2 * DAY] = spot[s][START - 3 * DAY] = flat(1)
    assert breadth_state(spot, START)["persistent"] == 0


def test_delayed_exit_and_full_account_equity():
    # Old exits are never delayed. Compute the trigger from the close, not the low.
    position = {"constant": -100., "slope": 1., "carry": 0., "out": END - STEP}
    book = {"cash": 1000, "positions": {"BTC": position, "ETH": {**position, "out": START + STEP}}}
    tape = dict.fromkeys(("BTC", "ETH"), Candle(100, 120, 1, 100))
    assert check_exit(book, tape, START, 1000, 1000) == (1000, None)
    tape["ETH"] = flat(74)
    _, event = check_exit(book, tape, START, 1000, 1000)
    assert event["symbols"] == ["BTC"] and event["observed"] == utc(START + STEP)
    assert position["out"] == START + 2 * STEP
    assert book["positions"]["ETH"]["out"] == START + STEP


def test_intraday_shock_does_not_change_sizing_or_reenter():
    prices = {t: flat(100) for t in range(START, END, STEP)}
    prices[START + STEP] = Candle(100, 100, 80, 80)
    prices[START + 2 * STEP] = flat(83)
    prices[START + 3 * STEP] = flat(87)
    rates = {t: .0001 for t in range(START, END, HOUR)}
    signals = {"ETH": {"side": 1, "sigma": .05, "blocks": [100] * 7}}
    cohort = [(START, signals, {"original": 1})]

    def compare(name):
        return play(cohort, {"ETH": prices}, {"ETH": rates}, [], END, None, POLICIES[name], "stress", hourly=True)

    a, b = compare("fast"), compare("breadth")
    assert a["trades"] == 1 and a["fills"][0]["exit_time"] == utc(START + 3 * STEP)
    assert a["fills"][0]["reason"] == "intraday"
    assert a["fills"][0]["quantity"] == b["fills"][0]["quantity"]
    assert a["fills"][0]["funding"] == 0
    assert b["fills"][0]["funding"] == pytest.approx(167 * .0001 * 100 * b["fills"][0]["quantity"])
    assert a["dd_pct"] > 6
    assert a["balance"] == pytest.approx(CAPITAL + a["fills"][0]["net"])
    assert b["balance"] > a["balance"]


def test_scaling_uses_prior_days_only_and_single_budget():
    tape = {t: flat(100 * exp(.01 * (t - START) / DAY + .02 * ((t // DAY) % 2)))
            for t in range(START - 31 * DAY, END, STEP)}
    prices = dict.fromkeys(SYMBOLS, tape)
    decisions = prepare(prices, basket(), START, END)
    assert len(decisions[0][1]) == 3
    tape[START + STEP] = flat(100000)
    assert prepare(prices, basket(), START, END) == decisions


def record(t=1000):
    return {"sent": t, "received": t + 10, "book": {"coin": "BTC", "time": t,
            "levels": [[{"px": "99999", "sz": "1"}], [{"px": "100001", "sz": "1"}]]}}


def test_depth_rejects_stale_shallow_and_mismatched_books():
    assert sweep([(100, Decimal(1)), (102, Decimal(2))], Decimal(2)) == 101
    with pytest.raises(ValueError, match="depth"):
        sweep([(100, Decimal(1))], Decimal(2))
    assert impact(record(), record(1800))["round_trip_bp"] == pytest.approx(9.2)
    with pytest.raises(ValueError):
        impact(record(), record())
    with pytest.raises(ValueError):
        depth({**record(), "received": 7000})
    crossed = record()
    crossed["book"]["levels"].reverse()
    with pytest.raises(ValueError, match="crossed"):
        depth(crossed)


def test_missing_or_malformed_mainnet_history_fails():
    data = [{"t": START, "T": START + STEP - 1, "s": "ETH", "i": "5m", "o": 1, "h": 2, "l": 1, "c": 1}]
    assert len(bars(data, "ETH", "5m", START, START + STEP)) == 1
    with pytest.raises(ValueError):
        bars(data, "ETH", "5m", START, START + WEEK)
    data[0]["h"] = "NaN"
    with pytest.raises(ValueError):
        bars(data, "ETH", "5m", START, START + STEP)
    with pytest.raises((KeyError, ValueError)):
        load_market({"BTC": {"history": []}})


def test_historical_fee_check_is_aggregate_and_never_double_counts_builder():
    fill = dict(coin="SOL", px="100", sz="2", fee="0.2", builderFee="0.11", feeToken="USDC",
                crossed=True, tid=123, oid=1, side="B", time=1000)
    replies = {"userFees": {"userCrossRate": ".00045", "userAddRate": ".00015"},
               "userFills": [fill, fill],
               "orderStatus": {"status": "order", "order": {"status": "filled", "order": {**fill, "origSz": "2"}}}}
    report = check("0x" + "a" * 40, lambda request: replies[request["type"]])
    assert report["crossed"] == {"fills": 1, "builder_fills": 1, "effective_bps": 10., "builder_bps": 5.5}
    assert report["markets"]["SOL"]["latest_order"] == "matched"
    assert "oid" not in str(report)
    replies["userFills"] = [fill, {**fill, "fee": ".22"}]
    with pytest.raises(ValueError, match="conflicting"):
        check("0x" + "a" * 40, lambda request: replies[request["type"]])
