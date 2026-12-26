"""Each closed paper trade teaches every part of the bot once, under the name that part is asked for."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import config
from src.core.cycles.trading_cycle import _process_closed_trades
from src.data import database as db
from src.signals.agent_scoring import AgentScorer
from src.signals.kelly_sizing import KellySizer
from src.trading.paper_trader import PaperTrader
from src.trading.portfolio_rotation import RotationDecision


@pytest.fixture
def trader(monkeypatch):
    db.init_db()
    db.init_paper_account(10_000.0)
    monkeypatch.setattr("src.trading.paper_trader.hl.get_all_mids", lambda: {"BTC": 100.0})
    monkeypatch.setattr(config, "TRADE_QUALITY_FEE_EV_GATE_ENABLED", False)
    paper = PaperTrader(
        agent_scorer=AgentScorer(), kelly_sizer=KellySizer(),
        shadow_tracker=SimpleNamespace(rows=[], record_trade=lambda row: paper.shadow_tracker.rows.append(row)),
    )
    monkeypatch.setattr(paper.rotation_manager, "decide", lambda *a, **k: RotationDecision("open", "test", 0.8))
    return paper


def test_a_closed_trade_is_booked_once(trader):
    strategy = {"id": None, "name": "test", "strategy_type": "breakout", "current_score": 0.8, "side": "long",
                "parameters": {"coins": ["BTC"]}}
    asked = []
    sizing = trader.kelly_sizer.get_sizing
    trader.kelly_sizer.get_sizing = lambda **kw: asked.append(kw["strategy_key"]) or sizing(**kw)
    trader.execute_strategy_signals([strategy], regime_data={})
    trade, = db.get_open_paper_trades()
    trader._close_trade(trade, 110.0, "take_profit")

    arena = []
    _process_closed_trades(SimpleNamespace(
        arena=SimpleNamespace(record_trade_for_strategy=lambda *a, **k: arena.append(a)), kelly_sizer=trader.kelly_sizer,
        agent_scorer=trader.agent_scorer, shadow_tracker=trader.shadow_tracker,
    ), trader.drain_closed_events())

    name = "strategy:breakout"
    assert asked == [name]
    assert {key: len(rows) for key, rows in trader.kelly_sizer._strategy_outcomes.items()} == {name: 1}
    score = trader.agent_scorer.scores[name]
    pnl = db.get_paper_trade_history(limit=1)[0]["pnl"]
    assert pnl > 0 and (score.total_signals, score.correct_signals, score.total_pnl) == (1, 1, pnl)
    assert [row["signal_source"] for row in trader.shadow_tracker.rows] == [name]
    (kind, money, _), = arena
    assert (kind, money) == ("breakout", pnl)
