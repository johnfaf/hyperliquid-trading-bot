"""The check that a trade's costs fit what it can win and lose."""
from types import SimpleNamespace

import pytest

import config
from src.data import database as db
from src.signals.decision_firewall import DecisionFirewall
from src.signals.ev_gate import check_costs
from src.signals.signal_schema import RiskParams, SignalSide, SignalSource, TradeSignal


def _signal(stop=0.02, target=0.05, leverage=3.0, coin="BTC", side=SignalSide.LONG, **kwargs):
    risk = RiskParams(stop_loss_pct=stop, take_profit_pct=target, risk_basis="price", enforce_reward_to_risk=False)
    return TradeSignal(coin=coin, side=side, confidence=0.5, source=SignalSource.STRATEGY, reason="test",
                       strategy_type="trend_following", leverage=leverage, entry_price=100.0, risk=risk, **kwargs)


@pytest.fixture(autouse=True)
def limit(monkeypatch):
    monkeypatch.setattr(config, "EV_GATE_ENABLED", True)
    monkeypatch.setattr(config, "EV_GATE_MAX_COST_SHARE", 0.10)


def test_the_numbers_say_how_often_an_idea_must_win():
    ok, why, numbers = check_costs(_signal(), {"total_bps": 21.0})
    assert ok and why == ""
    # 2% down or 5% up: by chance the target comes first in 2 of 7 cases; 0.21% of costs ask for three points more.
    assert numbers["by_chance"] == pytest.approx(2 / 7, abs=1e-4)
    assert numbers["must_win"] == pytest.approx(2 / 7 + 0.03, abs=1e-4)
    assert (numbers["cost_bps"], numbers["stop_bps"], numbers["target_bps"]) == (21.0, 200.0, 500.0)


def test_a_trade_that_mostly_pays_costs_is_refused():
    ok, why, _ = check_costs(_signal(), {"total_bps": 71.0})
    assert not ok
    assert why == "Costs too high: 0.71% for a stop at 2.00% and a target at 5.00%, so 39% must win instead of 29%"
    assert check_costs(_signal(), {"total_bps": 69.0})[0]


@pytest.mark.parametrize("confidence", [0.1, 0.34, 0.9])
def test_neither_confidence_nor_a_low_win_rate_plays_a_part(confidence):
    """With these stops and targets a third of the trades wins.  The old gate took that for a reason to refuse."""
    signal = _signal()
    signal.confidence = confidence
    assert check_costs(signal, {"total_bps": 19.0})[0]


@pytest.mark.parametrize("leverage", [1.0, 3.0, 10.0])
def test_leverage_changes_nothing(leverage):
    """Costs, stop and target are all moves of the price; leverage makes each of them larger alike."""
    signal = _signal(leverage=leverage)
    signal.risk = RiskParams(stop_loss_pct=0.02 * leverage, take_profit_pct=0.05 * leverage, risk_basis="roe",
                             enforce_reward_to_risk=False)
    _, _, numbers = check_costs(signal, {"total_bps": 21.0})
    assert numbers["must_win"] == pytest.approx(2 / 7 + 0.03, abs=1e-4)


def test_no_check_when_switched_off_or_without_a_stop(monkeypatch):
    assert check_costs(SimpleNamespace(leverage=1, risk=RiskParams(stop_loss_pct=0.0)), {"total_bps": 900.0}) == (True, "", {})
    monkeypatch.setattr(config, "EV_GATE_ENABLED", False)
    assert check_costs(_signal(), {"total_bps": 900.0}) == (True, "", {})


def _market(monkeypatch, bid=99.9, ask=100.1, funding=0.0):
    monkeypatch.setattr("src.data.hyperliquid_client.get_asset_contexts",
                        lambda: {"BTC": {"impactPxs": [str(bid), str(ask)], "funding": funding}})


def test_the_firewall_refuses_a_coin_with_a_wide_spread(monkeypatch):
    db.init_db()
    monkeypatch.setattr(config, "DATA_READINESS_GATE_ENABLED", False)
    firewall = DecisionFirewall({"enable_predictive_derisk": False, "min_confidence": 0.0, "event_risk_enabled": False})
    _market(monkeypatch)
    signal = _signal()
    assert firewall.validate(signal, regime_data={}, open_positions=[], account_balance=10_000)[0] is True
    assert signal.context["ev_breakdown"]["cost_bps"] == pytest.approx(29.0)      # fees 9, spread twice 10

    _market(monkeypatch, bid=99.0, ask=101.0)
    ok, why = firewall.validate(_signal(), regime_data={}, open_positions=[], account_balance=10_000)
    assert not ok and why.startswith("Costs too high: 2.09%")
    assert firewall.get_stats()["rejected_costs"] == 1
