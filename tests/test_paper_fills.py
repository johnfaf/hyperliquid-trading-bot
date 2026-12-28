"""A paper trade pays the spread of its coin, on every way into it and out of it.

Until December 2026 the account assumed 0.01% to 0.05% for every coin, though the spread of four coins out of five is
wider, and copied trades and direct ideas paid none at all.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import config
from src.core.cycles import trading_cycle as cycle
from src.data import database as db
from src.signals.signal_schema import RiskParams, SignalSide, SignalSource, TradeSignal
from src.trading.copy_trader import CopyTrader
from src.trading.paper_risk import paper_fill, size_for_planned_stop, slippage_cost
from src.trading.paper_trader import PaperTrader
from src.trading.portfolio_rotation import RotationDecision

WIDE = {"THIN": {"impactPxs": ["99.0", "101.0"], "funding": "0"}}  # the middle is 100, half the spread is 1%


@pytest.fixture
def market(monkeypatch):
    db.init_db()
    db.init_paper_account(10_000.0)
    monkeypatch.setattr("src.data.hyperliquid_client.get_asset_contexts", lambda: WIDE)
    for name in ("paper_trader", "copy_trader"):
        monkeypatch.setattr(f"src.trading.{name}.hl.get_all_mids", lambda: {"THIN": 100.0})
    monkeypatch.setattr(config, "PAPER_WATCH_ENABLED", False)
    monkeypatch.setattr(config, "COPY_TRADER_ENABLED", True)
    monkeypatch.setattr(config, "PAPER_FUNDING_LEDGER_ENABLED", False)
    return monkeypatch


def strategy(side):
    trader = PaperTrader()
    trader.rotation_manager.decide = lambda *a, **k: RotationDecision("open", "test", 0.8)
    trader.execute_strategy_signals([{
        "id": None, "name": "test", "strategy_type": "breakout", "current_score": 0.8, "side": side,
        "parameters": {"coins": ["THIN"], "avg_leverage": 2},
    }], regime_data={})
    return trader


def copied_wallet(side):
    trader = CopyTrader()
    trader.rotation_manager.decide = lambda *a, **k: RotationDecision("open", "test", 0.8)
    trader.execute_copy_signals([{
        "type": "copy_open", "coin": "THIN", "side": side, "price": 100.0, "leverage": 2, "confidence": 0.8,
        "source_trader": "0x" + "5e" * 20,
    }], regime_data={})
    return trader


def direct_idea(side):
    signal = TradeSignal(coin="THIN", side=SignalSide(side), confidence=0.8, source=SignalSource.OPTIONS_FLOW,
                         strategy_type="options_momentum", reason="test", entry_price=100.0, leverage=2.0,
                         position_pct=0.04, risk=RiskParams())
    signal.context["firewall_approved"] = True
    container = SimpleNamespace(firewall=None, agent_scorer=None, live_trader=None)
    assert cycle._open_direct_paper_trade(container, signal, 10_000.0, None, "options_flow", {})
    return PaperTrader()


@pytest.mark.parametrize("way", [strategy, copied_wallet, direct_idea])
@pytest.mark.parametrize("side, entry, exit_price", [("long", 101.0, 99.0), ("short", 99.0, 101.0)])
def test_getting_in_and_out_costs_half_the_spread_each_time(market, way, side, entry, exit_price):
    trader = way(side)
    trade, = db.get_open_paper_trades()
    assert trade["entry_price"] == pytest.approx(entry)
    assert trade["stop_loss"] < 100.0 < trade["take_profit"] if side == "long" else trade["take_profit"] < 100.0 < trade["stop_loss"]
    meta = json.loads(trade["metadata"]) if isinstance(trade["metadata"], str) else trade["metadata"]
    assert (meta["intended_entry_price"], meta["half_spread"]) == (100.0, pytest.approx(0.01))

    trader._close_trade(trade, 100.0, "time_limit")
    closed, = db.get_paper_trade_history(limit=1)
    amount = trade["size"] * trade["leverage"]
    assert closed["exit_price"] == pytest.approx(exit_price)
    fees = (entry + exit_price) * amount * config.PAPER_TRADING_TAKER_FEE_BPS / 10_000
    assert closed["pnl"] == pytest.approx(-2.0 * amount - fees, abs=0.02)
    meta = json.loads(closed["metadata"]) if isinstance(closed["metadata"], str) else closed["metadata"]
    assert meta["total_slippage_cost"] == pytest.approx(2.0 * amount, abs=0.001)


def test_a_narrow_spread_still_costs_the_assumed_slippage(monkeypatch):
    monkeypatch.setattr(config, "PAPER_TRADING_SLIPPAGE_MIN_BPS", 2.0)
    monkeypatch.setattr(config, "PAPER_TRADING_SLIPPAGE_MAX_BPS", 2.0)
    assert paper_fill(100.0, "long", half_spread=0.00001) == pytest.approx(100.02)
    assert paper_fill(100.0, "long", is_entry=False) == pytest.approx(99.98)
    assert paper_fill(100.0, "short") == pytest.approx(99.98)
    assert paper_fill(100.0, "short", is_entry=False) == pytest.approx(100.02)
    assert slippage_cost("short", 100.0, 99.0, 3.0, 2.0) == 6.0
    assert slippage_cost("short", 100.0, 101.0, 3.0, 2.0) == 0.0  # better than the middle costs nothing


def test_the_planned_loss_counts_the_spread_at_the_stop(monkeypatch):
    monkeypatch.setattr(config, "PAPER_WATCH_ENABLED", False)
    monkeypatch.setattr(config, "PAPER_MAX_PLANNED_STOP_LOSS_PCT", 0.0025)

    def size(spread):
        return size_for_planned_stop(balance=10_000.0, side="long", entry=100.0, stop=98.0, size=1_000.0, leverage=2.0,
                                     execution_role="taker", half_spread=spread)
    (narrow, plan), (wide, wide_plan) = size(0.0), size(0.01)
    assert wide < narrow * 0.8
    assert plan["planned_stop_loss_usd"] == wide_plan["planned_stop_loss_usd"] == pytest.approx(25.0)
