from datetime import UTC, datetime
from hashlib import sha256
from math import log
from statistics import variance

import pytest

from scripts.capture_gap_sessions import capture
from scripts.run_turnover_study import screen
from scripts.turnover_inputs import pinned
from src.backtest.lower_turnover import (
    CAPITAL, DAY, MINUTE, STEP, Candle, Position, Session, compare, daily, gap, regime_effect, relative_value,
    schedule, simulate, trend,
)

T = int(datetime(2024, 1, 1, tzinfo=UTC).timestamp() * 1000)


def q(price):
    return Candle(price, price + 1., price - 1., price)


def test_gap_only_uses_prior_close_open_and_completed_first_half_hour():
    a = Session("earlier", T - DAY, T - DAY + 78 * STEP)
    b = Session("today", T, T + 42 * STEP)
    tape = {a.end - STEP: q(100.), T: q(97.), T + 5 * STEP: q(99.)}
    prices = {"TSLA": tape, "NVDA": {**tape, T: q(10.)}, "MSFT": {**tape, T: q(97.5)}}
    signal = gap(a, b, prices)
    assert signal.weights == {"TSLA": 1.}
    assert signal.decision == T + 30 * MINUTE and signal.entry == T + 35 * MINUTE
    assert signal.exit == b.end - 15 * MINUTE
    tape[signal.entry] = q(400.)
    assert signal == gap(a, b, prices)
    tape[T + 5 * STEP] = q(100.)
    assert gap(a, b, {"TSLA": tape}) is None


def test_weekly_timing_filter_and_fold_boundary():
    closes = [log(100) + i * .005 + (.003 if i % 2 else 0) for i in range(31)]
    assert trend(T, closes).weights == {"BTC": 1.}
    assert trend(T, [-x for x in closes]).weights == {"BTC": -1.}
    assert trend(T, closes[:-1] + [closes[-1] - .05]) is None
    assert not trend(T, closes[:-1] + [closes[-1] + .1]).features["quiet"]
    tape = {T + i * DAY - STEP: q(50000 * (1 + .005 * i + (.001 if i % 2 else 0))) for i in range(-30, 15)}
    old = daily(tape, T)
    tape[T] = q(1.)
    assert daily(tape, T) == old
    trades, counts = schedule([], {"BTC": tape, "ETH": tape}, T, T + 10 * DAY)
    assert counts["mondays"] == 2 and counts["trend_censored"] == 1
    assert len(trades["momentum"]) == 1 and set(p.decision for p in trades["volatility"]) <= {T}
    assert trades["momentum"][0].exit < T + 7 * DAY


def test_hedge_has_unit_gross_exposure_and_estimated_beta_cancels_at_entry():
    x = [10 + .02 * (i % 2) for i in range(31)]
    y = [1.2 * v - 4 for v in x]
    assert relative_value(T, x, y) is None
    assert relative_value(T, x, [-v for v in y]) is None
    assert variance(x) > 0
    y[-1] += .04
    p = relative_value(T, x, y)
    assert p.features["z"] >= 2 and p.weights["ETH"] < 0 < p.weights["BTC"]
    assert p.weights["BTC"] + p.features["beta"] * p.weights["ETH"] == pytest.approx(0.)
    assert sum(map(abs, p.weights.values())) == pytest.approx(1.)
    assert p.decision < p.entry < p.exit < T + 3 * DAY


def test_both_legs_charge_costs_and_opposing_funding_without_double_notional():
    p = Position(T - 2 * STEP, T - STEP, T + STEP, {"ETH": .4, "BTC": -.6}, {})
    books = {s: {u: q(v) for u in (T - STEP, T, T + STEP)} for s, v in (("BTC", 50000), ("ETH", 2500))}
    rates = {"BTC": {T: .001}, "ETH": {T: .0002}}
    result = compare([p], books, rates, 20)
    row = result["base"]["fills"][0]
    assert len(row["legs"]) == 2
    assert 9995 < sum(x["quantity"] * x["entry"] * 1.00045 for x in row["legs"]) <= CAPITAL
    for leg in row["legs"]:
        px = books[leg["symbol"]][T].open
        assert leg["funding"] == pytest.approx(leg["side"] * leg["quantity"] * px * rates[leg["symbol"]][T])
        assert leg["fees"] > 0 and leg["spread"] > 0 and leg["slippage"] > 0
        assert leg["net"] == pytest.approx(leg["gross"] - sum(leg[k] for k in ("slippage", "spread", "fees", "funding")))
    assert row["net"] == pytest.approx(sum(leg["net"] for leg in row["legs"]))
    assert result["stress"]["net"] < result["base"]["net"] < 0
    assert result["stress"]["after_overhead"] == result["stress"]["measured_balance"] - 20
    del rates["ETH"][T]
    with pytest.raises(KeyError):
        simulate([p], books, rates, "base")


def test_equity_quantities_costs_marked_risk_and_no_reuse():
    p = Position(T - STEP, T, T + STEP, {"AAPL": 1.}, {})
    prices = {"AAPL": {T: Candle(100, 120, 80, 100), T + STEP: q(110)}}
    stats = simulate([p], prices, {}, "base")
    assert stats["net"] == pytest.approx(99 * (110 * .9998 - 100 * 1.0002))
    assert stats["drawdown_bound_pct"] > 30 and stats["closed_drawdown_pct"] == 0
    with pytest.raises(ValueError, match="overlap"):
        simulate([p, p], prices, {}, "base")
    with pytest.raises(ValueError, match="exposure"):
        simulate([p._replace(weights={"AAPL": 2.})], prices, {}, "base")


def test_filter_attributes_missed_winners_and_resizing():
    all_ = {"net": 60., "fills": [{"signal": k, "net": n} for k, n in enumerate([40., -10., 30.])]}
    kept = {"net": 31., "fills": [{"signal": 2, "net": 31.}]}
    effects = regime_effect(all_, kept)
    assert effects["selection"] == -30 and effects["resizing"] == 1 and effects["lift"] == -29
    assert effects["avoided_losses"] == 10 and effects["foregone_wins"] == 40
    with pytest.raises(ValueError, match="introduce"):
        regime_effect(kept, all_)
    empty = compare([], {}, {}, 20.)
    assert "sample" in screen(empty["stress"], 20.)


def test_refuses_wrong_input_digest_and_repeated_page_tokens(tmp_path):
    path = tmp_path / "data"
    path.write_bytes(b"drift")
    with pytest.raises(ValueError, match="checksum"):
        pinned(path, sha256(b"original").hexdigest())

    class Fake:
        def get(self, url, query):
            if "calendar" in url:
                return [{"date": d, "open": "09:30", "close": "16:00"} for d in ("2023-12-29", "2026-11-30")]
            return {"bars": {}, "next_page_token": "again"}

    with pytest.raises(ValueError, match="page token"):
        capture(Fake())
