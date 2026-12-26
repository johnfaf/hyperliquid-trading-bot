"""What the firewall approves is what gets opened, and no penalty is applied twice."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import config
from src.core.cycles import trading_cycle as cycle
from src.data import database as db
from src.signals.decision_firewall import DecisionFirewall
from src.signals.signal_schema import RiskParams, SignalSide, SignalSource, TradeSignal
from src.trading.copy_trader import CopyTrader
from src.trading.paper_trader import PaperTrader
from src.trading.portfolio_rotation import RotationDecision


class ReducingFirewall:
    """Halves the confidence, quarters the size and clamps the leverage, like a cautious market regime."""

    def __init__(self):
        self.seen = []

    def validate(self, signal, **kwargs):
        self.seen.append((bool(kwargs.get("dry_run")), signal.confidence, signal.position_pct, signal.leverage))
        signal.confidence *= 0.5
        signal.position_pct *= 0.25
        signal.leverage = 1.0
        signal.context["ev_breakdown"] = {"ev_bps": 80.0, "cost_bps": 17.0}
        return True, "approved"


@pytest.fixture
def paper(monkeypatch):
    db.init_db()
    db.init_paper_account(10_000.0)
    for name in ("paper_trader", "copy_trader"):
        monkeypatch.setattr(f"src.trading.{name}.hl.get_all_mids", lambda: {"BTC": 100.0})
    monkeypatch.setattr(PaperTrader, "_apply_slippage", staticmethod(lambda price, *a, **k: price))
    monkeypatch.setattr(config, "PAPER_MAX_PLANNED_STOP_LOSS_PCT", 0.0)  # so that the size is not cut again
    monkeypatch.setattr(config, "PAPER_WATCH_ENABLED", False)
    monkeypatch.setattr(config, "COPY_TRADER_ENABLED", True)
    return monkeypatch


def opened():
    trade, = db.get_open_paper_trades()
    meta = trade["metadata"]
    return trade, json.loads(meta) if isinstance(meta, str) else meta


def test_strategy_route_opens_what_was_approved(paper):
    firewall = ReducingFirewall()
    trader = PaperTrader(firewall=firewall)
    paper.setattr(trader.rotation_manager, "decide", lambda *a, **k: RotationDecision("open", "test", 0.8))
    trader.execute_strategy_signals([{
        "id": None, "name": "test", "strategy_type": "momentum_long", "current_score": 0.8, "side": "long",
        "parameters": {"coins": ["BTC"], "avg_leverage": 4},
    }], regime_data={})
    trial, final = firewall.seen
    assert trial[0] and not final[0]
    assert final[1:] == trial[1:], "the first check must not leave its reductions behind"
    trade, meta = opened()
    share = final[2] * 0.25
    assert trade["leverage"] == 1.0
    assert trade["size"] * trade["entry_price"] == pytest.approx(10_000 * share)
    assert trade["stop_loss"] == pytest.approx(100 * (1 - config.PAPER_TRADING_STOP_LOSS_PCT))
    assert meta["confidence"] == pytest.approx(final[1] * 0.5)


def test_copy_route_opens_what_was_approved(paper):
    firewall = ReducingFirewall()
    trader = CopyTrader(firewall=firewall)
    paper.setattr(trader, "_refresh_copy_guardrail_status", lambda: {"status": "active"})
    paper.setattr(trader.rotation_manager, "decide", lambda *a, **k: RotationDecision("open", "test", 0.8))
    trader.execute_copy_signals([{
        "type": "copy_open", "coin": "BTC", "side": "long", "price": 100.0, "leverage": 3, "confidence": 0.8,
        "source_trader": "0xabc0000000000000000000000000000000000000",
    }], regime_data={})
    trial, final = firewall.seen
    assert final[1:] == trial[1:]
    trade, meta = opened()
    assert trade["leverage"] == 1.0
    # 5% of the balance times the confidence, and a quarter of that as the firewall wanted
    assert trade["size"] * trade["entry_price"] == pytest.approx(10_000 * 0.05 * 0.4 * 0.25)
    assert meta["confidence"] == pytest.approx(0.4)


def test_the_market_regime_reduces_a_direct_trade_once(paper):
    paper.setattr(config, "DATA_READINESS_GATE_ENABLED", False)
    paper.setattr(config, "EV_GATE_ENABLED", False)
    paper.setattr(cycle, "is_live_trading_active", lambda _container: False)
    firewall = DecisionFirewall({"enable_predictive_derisk": False, "funding_risk_enabled": False,
                                 "block_unknown_sources": False, "max_signals_per_source_per_day": 0})
    container = SimpleNamespace(firewall=firewall, agent_scorer=None, live_trader=None)
    signal = TradeSignal(coin="BTC", side=SignalSide.LONG, confidence=0.8, source=SignalSource.OPTIONS_FLOW,
                         reason="test", strategy_type="options_momentum", entry_price=100.0, leverage=2.0,
                         position_pct=0.04, risk=RiskParams())
    regime = {"strategy_guidance": {"size_modifier": 0.5}}
    balance = cycle._admit_direct_entry(container, signal, regime, None)
    assert balance == 10_000.0
    assert cycle._open_direct_paper_trade(container, signal, balance, None, "options_flow", {})
    trade, _ = opened()
    assert trade["size"] * trade["entry_price"] == pytest.approx(10_000 * 0.04 * 0.5)


def test_every_refusal_is_counted(paper):
    """A macro refusal raised a KeyError, so the direct routes reported a broken check instead."""
    paper.setattr(config, "DATA_READINESS_GATE_ENABLED", False)
    paper.setattr(config, "EV_GATE_ENABLED", False)
    firewall = DecisionFirewall({"enable_predictive_derisk": False, "funding_risk_enabled": False,
                                 "block_unknown_sources": False, "max_signals_per_source_per_day": 0})
    signal = TradeSignal(coin="BTC", side=SignalSide.LONG, confidence=0.8, source=SignalSource.STRATEGY,
                         reason="test", strategy_type="momentum_long", entry_price=100.0)
    regime = {"strategy_guidance": {}, "macro_block_new_entries": True, "macro_reasons": ["war"]}
    assert firewall.validate(signal, regime_data=regime, open_positions=[]) == (
        False, "Macro regime blocks new entries: war")
    assert firewall.stats["rejected_macro_regime"] == 1
