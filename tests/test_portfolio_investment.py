from hashlib import sha256

import pytest

from scripts.build_investment_readiness import gates
from scripts.rehearse_investment_depth import quote, summarize
from scripts.run_investment_study import forecast_check
from src.backtest.exit_protection import DAY, STEP, WEEK
from src.backtest.lower_turnover import Candle
from src.backtest.portfolio_investment import (
    ARMS, CONTROL, PRIMARY, alternatives, calibration, decide, directional, heat, resize,
)
from src.backtest.portfolio_selection import Order
from src.backtest.shared_portfolio import SYMBOLS

W = 1796601600000


def test_asymmetric_preserves_short_and_basis():
    long = Order("BTC", 1, .25, "adaptive", 7)
    short = Order("ETH", -1, .5, "direction", 7)
    hedge = Order("SOL", -1, .25, "basis", 7)
    legs = [long, short, hedge]
    assert directional(legs, {"persistent": 1, "votes": [1] * 5}) == legs
    for state in ({"persistent": 0, "votes": [1] * 5}, {"persistent": 1, "votes": [1] * 4}):
        assert directional(legs, state) == [long._replace(weight=.125), short, hedge]


def test_forecast_past_labels_only_and_warmup():
    labels = [(W - i * WEEK, float(i)) for i in range(12, 0, -1)]
    assert calibration(labels, W) == (10., 12)
    assert calibration(labels[1:], W) == (2., 11)
    assert calibration(labels + [(W, None)], W + WEEK) == (10., 12)
    for bad in (labels[:-1], labels + [(W, 10.)], labels[:-2] + labels[-1:]):
        with pytest.raises(ValueError):
            calibration(bad, W)


def test_risk_adjustment_never_levers_or_assumes_negative_correlation_credit():
    legs = [Order("BTC", 1, .3, "direction", 7), Order("SOL", -1, .3, "direction", 7)]
    moves = dict.fromkeys(SYMBOLS, [.1, -.1] * 15)
    single = heat(legs[:1], moves)
    assert heat(legs, moves) == pytest.approx(2 ** .5 * single)
    assert resize(legs, .02, .04) == legs
    assert resize(legs, .08, .04)[0].weight == pytest.approx(.15)


def test_complements_only_for_ranges():
    r = [.03, -.03] * 15
    moves = {"BTC": r, "ETH": r, "SOL": r[:-7] + [x + .01 for x in r[-7:]]}
    pair, _ = alternatives(moves, dict.fromkeys(SYMBOLS, 0.), "range")
    assert len(pair) == 2 and sum(p.side * p.weight for p in pair) == 0
    moves["ETH"] = [0.] * 28 + [-.05, -.05]
    _, fade = alternatives(moves, dict.fromkeys(SYMBOLS, 0.), "range")
    assert fade == [Order("ETH", 1, .2, "direction", 2)]
    assert alternatives(moves, {}, "unstable") == ([], [])


def test_no_future_prices_or_double_booking():
    tape = {W - STEP - i * DAY: Candle(*([100. + i] * 4)) for i in range(31)}
    prices = dict.fromkeys(SYMBOLS, tape)
    state = {"regime": "range", "eth_factor": 1., "sides": {"BTC": 1}, "eth_leads": False,
             "breadth": 1, "persistent": 0, "votes": [1] * 4,
             "carry": dict.fromkeys(SYMBOLS, {"eligible": False})}
    before = decide(W, prices, state, [])
    tape.update({W: None, W + STEP: None, W + WEEK: None})
    assert before == decide(W, prices, state, [])
    assert set(before["legs"]) == set(ARMS)
    assert before["legs"]["diversified"] == before["legs"][CONTROL]
    assert len(before["legs"][PRIMARY]) == 1
    for legs in before["legs"].values():
        assert len({p.asset for p in legs}) == len(legs)
        assert sum(p.weight for p in legs) <= 1.


def test_risk_report_excludes_warmup_and_idle_periods():
    rows = {i: dict(forecast=x, observed_dd=y, samples=12, base_heat=.05)
            for i, (x, y) in enumerate(((.04, .05), (.05, .01), (.06, .07), (.01, .01)))}
    rows[5] = {**rows[0], "samples": 11}
    rows[6] = {**rows[0], "base_heat": 0}
    assert forecast_check(rows) == {"weeks": 4, "caught": 1, "missed": 1, "false_alarms": 1, "clear": 1}


def book(t, ask="100.01", qty="200"):
    return {"sent": t - 10, "received": t + 10,
            "book": {"coin": "ETH", "time": t, "levels": [
                [{"px": "99.99", "sz": qty}], [{"px": ask, "sz": qty}]]}}


def test_delayed_book_cannot_resize_the_order_or_hide_stale_depth():
    first, second = book(W), book(W + 800)
    measured = quote(first, second)
    assert measured["inside_model"] and measured["round_trip_bp"] == pytest.approx(11.)
    slipped = quote(first, book(W + 800, "103"))
    assert not slipped["inside_model"] and slipped["quantity"] == measured["quantity"]
    for bad in (book(W + 5001), first, book(W + 800, "99"), book(W + 800, qty=".001")):
        with pytest.raises(ValueError):
            quote(first, bad)
    with pytest.raises(ValueError):
        summarize([(first, second)] * 30)


def test_exact_drawdown_threshold_and_no_live_grant():
    costs = {"billed": {"cagr": 20., "dd_pct": 10.}, "high_fee": {"cagr": 18.}}
    quotes = {"instruments": {s: {"pairs": 10, "inside_model": 10} for s in SYMBOLS}}
    report = gates(costs, {"dd_p95": 9.}, quotes)
    assert report["annual"] and not report["drawdown"] and report["depth"]
    assert not report["authorization"] and report["execution"] is None


def test_dashboard_requires_session_and_pinned_data(tmp_path, monkeypatch, operator_session):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from src.ui.v2.app import create_app
    from src.ui.v2.routers import backtest

    path = tmp_path / "investment.json"
    path.write_bytes(b'{"source":"snapshot"}')
    monkeypatch.setattr(backtest, "INVESTMENT_REPORT", path)
    monkeypatch.setenv("DASHBOARD_AUTH_TOKEN", "private-test-session")
    client = TestClient(create_app(), base_url="https://testserver", headers={"Origin": "https://testserver"})
    assert client.get("/investment", follow_redirects=False).status_code == 303
    client = operator_session(client)
    assert "evidence unavailable" in client.get("/investment").text
    monkeypatch.setattr(backtest, "INVESTMENT_DIGEST", sha256(path.read_bytes()).hexdigest())
    assert "Readiness checks" in client.get("/investment").text
    path.write_bytes(b'{"source":"changed"}')
    assert backtest.investment_report() is None
