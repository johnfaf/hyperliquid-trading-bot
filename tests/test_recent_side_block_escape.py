"""What is stopped for past losses must not be stopped for ever.

A source, or copying as a whole, pauses once its finished trades clearly lost money.  From then on it closes no more
trades, so the rule would judge the same losses again and again.  After a rest one small paper trade may try again, and
its result decides what comes next.
"""
from __future__ import annotations

import json
from datetime import timedelta

import pytest

import config
from src.analysis.trade_analytics import rested
from src.core import clock_provider
from src.data import database as db
from src.signals.agent_scoring import AgentScorer
from src.signals.decision_firewall import DecisionFirewall
from src.signals.signal_schema import SignalSide, SignalSource, TradeSignal
from src.trading.copy_trader import CopyTrader
from src.trading.portfolio_rotation import RotationDecision

HOUR = 3600.0
WALLET = "0xabc0000000000000000000000000000000000000"


@pytest.fixture
def book(monkeypatch):
    """A paper account whose trades can be closed any number of hours ago."""
    db.init_db()
    db.init_paper_account(10_000.0)
    for name, value in (("DATA_READINESS_GATE_ENABLED", False), ("EV_GATE_ENABLED", False),
                        ("LIVE_TRADING_ENABLED", False), ("PER_COIN_SIDE_BLOCKLIST", "")):
        monkeypatch.setattr(config, name, value)

    def add(side, hours_ago=None, *, pnl=-20.0, coin="BTC", **meta):
        meta = {"source": "strategy", "source_key": "strategy:momentum", **meta}
        with db.get_connection() as conn:
            now = clock_provider.utc_now()
            iso = [(now - timedelta(hours=h)).isoformat() for h in ((hours_ago or 0) + 1, hours_ago or 0)]
            conn.execute(
                "INSERT INTO paper_trades (opened_at, closed_at, coin, side, entry_price, exit_price, size, leverage,"
                " pnl, status, metadata) VALUES (?, ?, ?, ?, 100, 99, 1, 1, ?, ?, ?)",
                (iso[0], None if hours_ago is None else iso[1], coin, side, pnl,
                 "open" if hours_ago is None else "closed", json.dumps(meta)))
    return add


def firewall(**extra):
    return DecisionFirewall({"enable_predictive_derisk": False, "funding_risk_enabled": False,
                             "block_unknown_sources": False, "max_signals_per_source_per_day": 0, **extra})


def signal(side="long", **kw):
    return TradeSignal(**{**dict(coin="ETH", side=SignalSide(side), confidence=0.8, source=SignalSource.STRATEGY,
                                 strategy_type="breakout", reason="test", entry_price=100.0, position_pct=0.04), **kw})


def test_a_rest_means_no_such_trade_open_or_just_closed():
    closed = [{"side": "long", "coin": "BTC", "closed_at": "2026-01-01T00:00:00+00:00", "metadata": {"source_key": "a:b"}}]
    start = 1767225600.0
    ask = dict(hours=24, side="long")
    assert not rested(closed, [], now=start + 23 * HOUR, **ask)
    assert rested(closed, [], now=start + 24 * HOUR, **ask)
    assert not rested(closed, [{"side": "LONG", "coin": "ETH"}], now=start + 99 * HOUR, **ask)
    assert rested(closed, [{"side": "short", "coin": "ETH"}], now=start + 99 * HOUR, **ask)
    now = start + HOUR
    assert rested(closed, [], hours=24, now=now, side="short")
    assert rested(closed, [], hours=24, now=now, coin="ETH") and not rested(closed, [], hours=24, now=now, coin="btc")
    assert rested(closed, [], hours=24, now=now, source="a:c") and not rested(closed, [], hours=24, now=now, source="a:b")
    assert not rested(closed, [], hours=24, now=now, source="a")  # the whole family of sources
    assert rested([{"side": "long", "closed_at": "unreadable"}], [], now=now, **ask)


def losing(source="strategy:breakout", trades=40):
    """A scorer that knows enough trades of this source, and nearly all of them lost money."""
    scorer = AgentScorer()
    for n in range(trades):
        result = 0.01 if n % 8 == 0 else -0.012
        scorer.record_outcome(source, scorer.record_signal(source, {}), 1_000 * result, result)
    return scorer


@pytest.mark.parametrize("side", ["long", "short"])
def test_a_side_or_a_coin_is_never_stopped_for_its_losses(book, side):
    """The refused trades of a losing side did as well as the others: docs/entry-rules.md."""
    for i in range(60):
        book(side, hours_ago=1 + i, coin="ETH", source_key="strategy:other")
    allowed = signal(side)
    assert firewall().validate(allowed, regime_data={}, open_positions=[]) == (True, "approved")
    assert (allowed.position_pct, allowed.confidence) == (0.04, 0.8)


def test_a_paused_source_may_try_one_small_trade_a_day(book):
    scorer = losing()
    assert scorer.get_source_policy("strategy:breakout")["status"] == "paused"
    book("long", hours_ago=30, source_key="strategy:breakout")
    allowed = signal()
    assert firewall(agent_scorer=scorer).validate(allowed, regime_data={}, open_positions=[])[0]
    assert allowed.position_pct == pytest.approx(0.02)
    # Looking twice, as the strategy and copy routes do, or restarting the bot changes nothing.
    fw = firewall(agent_scorer=scorer)
    assert fw.validate(signal(), regime_data={}, open_positions=[], dry_run=True)[0]
    assert fw.validate(signal(), regime_data={}, open_positions=[])[0]

    book("long", source_key="strategy:breakout")  # the trial is open: no second one
    ok, why = firewall(agent_scorer=scorer).validate(signal(), regime_data={}, open_positions=[])
    assert not ok and why == "Source allocator paused strategy:breakout: its last 40 trades returned -0.92% each on average"


def test_a_paused_source_stays_paused_meanwhile_and_with_real_money(book, monkeypatch):
    scorer = losing()
    book("long", hours_ago=30, source_key="strategy:breakout")
    assert not firewall(agent_scorer=scorer, recent_side_block_max_hours=0).validate(signal(), regime_data={}, open_positions=[])[0]
    monkeypatch.setattr(config, "LIVE_TRADING_ENABLED", True)
    assert not firewall(agent_scorer=scorer).validate(signal(), regime_data={}, open_positions=[])[0]
    monkeypatch.setattr(config, "LIVE_TRADING_ENABLED", False)
    assert firewall(agent_scorer=scorer).validate(signal(), regime_data={}, open_positions=[])[0]
    book("long", hours_ago=3, source_key="strategy:breakout")
    assert not firewall(agent_scorer=scorer).validate(signal(), regime_data={}, open_positions=[])[0]


@pytest.fixture
def copier(book, monkeypatch):
    monkeypatch.setattr(config, "COPY_TRADER_ENABLED", True)
    monkeypatch.setattr("src.trading.copy_trader.hl.get_all_mids", lambda: {"BTC": 100.0, "ETH": 100.0})
    trader = CopyTrader()
    monkeypatch.setattr(trader.rotation_manager, "decide", lambda *a, **k: RotationDecision("open", "test", 0.8))
    return trader


def copies(*coins, wallet=WALLET):
    return [{"type": "copy_open", "coin": coin, "side": "long", "price": 100.0, "leverage": 2, "confidence": 0.8,
             "source_trader": wallet} for coin in coins]


def test_blocked_copying_may_try_one_trade_a_day(book, copier):
    other = "0xdef0000000000000000000000000000000000000"
    for i in range(30):
        book("long", hours_ago=30 + i, source="copy_trade", source_key=f"copy_trade:{other}")
    opened = copier.execute_copy_signals(copies("BTC", "ETH"), regime_data={})
    assert [t["coin"] for t in opened] == ["BTC"], "one trial, not one per signal"
    assert copier._refresh_copy_guardrail_status()["status"] == "blocked"
    assert copier.execute_copy_signals(copies("ETH"), regime_data={}) == []


def test_copying_goes_on_until_there_are_enough_copies_to_tell(book, copier):
    for i in range(29):
        book("long", hours_ago=2 + i, source="copy_trade", source_key="copy_trade:0xdef")
    assert copier._refresh_copy_guardrail_status()["status"] == "insufficient"
    assert copier.execute_copy_signals(copies("BTC"), regime_data={})


def test_the_research_is_told_about_a_trial(book, copier, monkeypatch):
    """The copy research replays the guard's own verdicts and leaves out what it does not know, such as "trial"."""
    for i in range(30):
        book("long", hours_ago=30 + i, source="copy_trade", source_key="copy_trade:0xdef")
    seen = []
    monkeypatch.setattr(copier, "_capture_research_inputs", lambda signal, trade, guard, *rest: seen.append(guard["status"]))
    copier.execute_copy_signals(copies("BTC"), regime_data={})
    copier.execute_copy_signals(copies("ETH"), regime_data={})
    assert seen == ["trial", "blocked"]


def test_the_rest_rule_reads_what_the_trades_store(book):
    book("long", hours_ago=5)
    book("short")
    closed, open_trades = db.get_paper_trade_history(limit=10, mode="paper"), db.get_open_paper_trades()
    now = clock_provider.unix_now()
    assert not rested(closed, open_trades, hours=6, now=now, side="long", source="strategy:momentum")
    assert rested(closed, open_trades, hours=4, now=now, side="long", source="strategy:momentum")
    assert not rested(closed, open_trades, hours=4, now=now, side="short", coin="BTC")
