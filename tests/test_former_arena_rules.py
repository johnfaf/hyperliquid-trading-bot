"""The rules of the former Arena, which scripts.strategy_check and the Bitcoin studies still use."""
import numpy as np
import pytest

from src.backtest.simulator import HOUR_MS, Costs, simulate
from src.signals.alpha_arena import RULES, ArenaAgent, Backtester, candle_market
from src.signals.risk_policy import RiskPolicyEngine
from src.signals.signal_schema import RiskParams


def hourly(closes):
    opens = [closes[0], *closes[:-1]]
    return [{"open": o, "high": max(o, c) + 0.2, "low": min(o, c) - 0.2, "close": c, "volume": 1_000.0,
             "timestamp": 1_700_000_000_000 + i * HOUR_MS} for i, (o, c) in enumerate(zip(opens, closes))]


def orders(rule, bars, engine=None):
    return Backtester(engine or RiskPolicyEngine()).agent_orders(ArenaAgent(rule, rule, rule), "BTC", bars, candle_market(bars))


@pytest.fixture(scope="module")
def walk():
    return hourly(list(100 * np.exp(np.cumsum(np.random.default_rng(4).normal(0, 0.006, 400)))))


@pytest.mark.parametrize("rule", RULES)
def test_a_rule_speaks_up_and_never_looks_ahead(walk, rule):
    seen = orders(rule, walk)
    assert seen and {order.tag for order in seen} == {rule}
    assert all(order.exits.stop_pct > 0 and order.exits.max_hold_ms >= HOUR_MS for order in seen)
    crash = walk[:300] + hourly([1.0] * 100)
    for bar, twin in zip(crash[300:], walk[300:]):
        bar["timestamp"] = twin["timestamp"]
    known = walk[299]["timestamp"] + HOUR_MS
    assert [o for o in seen if o.time <= known] == [o for o in orders(rule, crash) if o.time <= known]


def test_two_of_the_ten_are_not_what_their_name_says(walk):
    def said(rule):
        return [(order.time, order.side) for order in orders(rule, walk)]

    assert said("contrarian") == said("mean_reversion") and "funding" not in " ".join(walk[0])
    calm = hourly([100.0] * 60)
    assert said("funding_arb") and not orders("funding_arb", calm)      # Two averages, no funding rate


def test_an_order_carries_the_exits_of_the_risk_policy_and_the_result_all_costs(monkeypatch):
    class Policy:
        def apply(self, signal, **_):
            signal.risk = RiskParams(stop_loss_pct=0.02, take_profit_pct=0.04, time_limit_hours=3.0,
                                     trailing_stop=False, risk_basis="price", enforce_reward_to_risk=False)
            return signal

    bars = hourly([100.0] * 45 + [101.0, 105.0] + [105.0] * 13)
    monkeypatch.setattr(Backtester, "_agent_generate_signal", lambda self, agent, seen, bar, coin="BTC": {
        "coin": coin, "side": "long", "confidence": 0.8, "price": bar["close"], "atr_pct": 0.02} if bar is bars[44] else None)
    order, = orders("momentum_long", bars, Policy())
    assert (order.time, order.side, order.leverage, order.fraction) == (bars[45]["timestamp"], 1, 2.0, pytest.approx(0.10))
    assert (order.exits.stop_pct, order.exits.target_pct, order.exits.max_hold_ms) == (
        pytest.approx(0.02), pytest.approx(0.04), 3 * HOUR_MS)

    # $1,000 notional; the 4% are counted from the fill, so $40 lose the slippage of the exit and both fees.
    trade, = simulate({"BTC": candle_market(bars)}, [order], capital=10_000.0, costs=Costs(4.5, 5.0)).trades
    assert trade["net"] == pytest.approx(40 - 1.44, abs=0.1)
